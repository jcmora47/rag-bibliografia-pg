"""API del asistente RAG sobre la bibliografía del proyecto de grado.

Endpoints:
    GET  /health      estado de Ollama, del índice y de los prompts
    GET  /catalogo    artículos indexados
    POST /indexar     (re)construye el índice desde los PDFs
    POST /preguntar   pregunta -> recuperación -> generación con citas
    GET  /metrics     métricas Prometheus
"""

from __future__ import annotations

import time
from contextlib import asynccontextmanager

import mlflow
import requests
from fastapi import FastAPI, HTTPException
from fastapi.responses import Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel, Field

import config
import metricas as M
import prompts
import rag


@asynccontextmanager
async def lifespan(app: FastAPI):
    # MLflow puede tardar en arrancar: se espera, pero la API funciona aunque no esté.
    mlflow.set_tracking_uri(config.MLFLOW_TRACKING_URI)
    for intento in range(20):
        try:
            mlflow.set_experiment(config.EXPERIMENTO_TRAZAS)
            print("MLflow conectado")
            break
        except Exception as error:  # noqa: BLE001
            print(f"Esperando MLflow ({intento + 1}/20): {error}")
            time.sleep(2)
    try:
        _, _, man = rag.cargar_indice()
        M.INDICE_FRAGMENTOS.set(man["fragmentos"])
        M.INDICE_DOCUMENTOS.set(man["documentos"])
    except FileNotFoundError:
        pass
    yield


app = FastAPI(title="RAG bibliografía — proyecto de grado",
              description="Ollama + RAG + MLflow + Prometheus sobre los artículos del aforo vehicular DTC + RILSA",
              version="1.0", lifespan=lifespan)


class Pregunta(BaseModel):
    pregunta: str = Field(min_length=3, examples=["¿Qué componentes usa SORT para el seguimiento?"])
    top_k: int = Field(default=4, ge=1, le=10)
    temperatura: float = Field(default=0.1, ge=0, le=2)
    prompt: str = Field(default=config.PROMPT_POR_DEFECTO, description="Versión del prompt: v1, v2…")


@app.get("/")
def inicio():
    return {"mensaje": "Asistente RAG de la bibliografía del proyecto de grado", "docs": "/docs"}


@app.get("/health")
def health():
    estado = {"api": "ok", "modelo_llm": config.MODELO_LLM, "modelo_embedding": config.MODELO_EMBEDDING,
              "prompts": prompts.disponibles()}
    try:
        tags = requests.get(f"{config.OLLAMA_URL}/api/tags", timeout=5).json()
        modelos = [m["name"] for m in tags.get("models", [])]
        estado["ollama"] = "ok"
        estado["modelos_descargados"] = modelos
        estado["faltan_modelos"] = [m for m in (config.MODELO_LLM, config.MODELO_EMBEDDING)
                                    if not any(x.split(":")[0] == m.split(":")[0] and
                                               (":" not in m or x == m) for x in modelos)]
    except Exception as e:  # noqa: BLE001
        estado["ollama"] = f"sin conexión: {e}"
    try:
        _, _, man = rag.cargar_indice()
        estado["indice"] = {k: man.get(k) for k in ("creado", "documentos", "paginas", "fragmentos", "modelo_embedding",
                                                     "encabezado_en_embedding")}
    except FileNotFoundError:
        estado["indice"] = "no existe: ejecuta POST /indexar"
    return estado


@app.get("/catalogo")
def catalogo():
    try:
        _, fragmentos, man = rag.cargar_indice()
    except FileNotFoundError as e:
        raise HTTPException(404, str(e)) from e
    docs = {}
    for f in fragmentos:
        d = docs.setdefault(f["doc_id"], {"id": f["doc_id"], "referencia": f["referencia"], "titulo": f["titulo"],
                                          "fragmentos": 0})
        d["fragmentos"] += 1
    return {"documentos": sorted(docs.values(), key=lambda d: int(d["id"])), "omitidos": man["omitidos"]}


@app.post("/indexar")
def indexar():
    try:
        man = rag.indexar()
    except Exception as error:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=str(error)) from error
    M.INDICE_FRAGMENTOS.set(man["fragmentos"])
    M.INDICE_DOCUMENTOS.set(man["documentos"])
    return man


@mlflow.trace(name="generar_respuesta_llm", span_type="LLM")
def generar(pregunta: str, fragmentos: list[dict], temperatura: float, version_prompt: str) -> dict:
    p = prompts.cargar(version_prompt)
    r = requests.post(f"{config.OLLAMA_URL}/api/generate", json={
        "model": config.MODELO_LLM,
        "system": p["sistema"],
        "prompt": p["plantilla"].format(contexto=prompts.construir_contexto(fragmentos), pregunta=pregunta),
        "stream": False,
        "options": {"temperature": temperatura, "num_ctx": 6144, "seed": 1211},
    }, timeout=600)
    if r.status_code >= 400:
        raise RuntimeError(f"Ollama respondió {r.status_code}: {r.text[:500]}")
    d = r.json()
    gen_s = d.get("eval_duration", 0) / 1e9
    return {"respuesta": d["response"].strip(),
            "tokens_entrada": d.get("prompt_eval_count", 0), "tokens_salida": d.get("eval_count", 0),
            "duracion_ollama": d.get("total_duration", 0) / 1e9, "duracion_generacion": gen_s,
            "carga_modelo": d.get("load_duration", 0) / 1e9,
            "tokens_por_segundo": d.get("eval_count", 0) / gen_s if gen_s else 0.0}


@mlflow.trace(name="pipeline_rag", span_type="CHAIN")
def ejecutar_rag(datos: Pregunta) -> dict:
    p = prompts.cargar(datos.prompt)
    try:
        mlflow.update_current_trace(tags={"prompt_version": p["version"], "prompt_huella": p["huella"],
                                          "modelo_llm": config.MODELO_LLM, "top_k": str(datos.top_k)})
    except Exception:  # noqa: BLE001  (sin MLflow la API sigue funcionando)
        pass
    rec = rag.recuperar(datos.pregunta, datos.top_k)
    gen = generar(datos.pregunta, rec["fragmentos"], datos.temperatura, datos.prompt)
    analisis = prompts.analizar_respuesta(gen["respuesta"], rec["fragmentos"])

    v = p["version"]
    M.DURACION_RAG.observe(rec["tiempo_recuperacion"])
    for f in rec["fragmentos"]:
        M.SIMILITUD_RAG.observe(f["similitud"])
    M.TOKENS_ENTRADA.labels(v).inc(gen["tokens_entrada"])
    M.TOKENS_SALIDA.labels(v).inc(gen["tokens_salida"])
    M.DURACION_GENERACION.observe(gen["duracion_generacion"])
    if gen["tokens_por_segundo"]:
        M.VELOCIDAD.observe(gen["tokens_por_segundo"])
    M.CITAS.labels(v).inc(len(analisis["citas"]))
    M.CITAS_INVALIDAS.labels(v).inc(len(analisis["citas_invalidas"]))
    if analisis["abstencion"]:
        M.ABSTENCIONES.labels(v).inc()
    elif not analisis["citas"]:
        M.RESPUESTAS_SIN_CITA.labels(v).inc()

    return {"pregunta": datos.pregunta, "respuesta": gen["respuesta"], **analisis,
            "modelo": config.MODELO_LLM, "prompt": v, "prompt_huella": p["huella"],
            "top_k": datos.top_k, "temperatura": datos.temperatura,
            **{k: gen[k] for k in ("tokens_entrada", "tokens_salida", "duracion_ollama", "duracion_generacion",
                                   "carga_modelo", "tokens_por_segundo")},
            "tiempo_recuperacion": rec["tiempo_recuperacion"],
            "fuentes": [{**{k: f[k] for k in ("doc_id", "referencia", "pagina", "similitud")},
                         "extracto": f["texto"][:300]} for f in rec["fragmentos"]]}


@app.post("/preguntar")
def preguntar(datos: Pregunta):
    inicio = time.perf_counter()
    try:
        prompts.cargar(datos.prompt)
    except ValueError as e:
        M.CONSULTAS.labels("error", datos.prompt).inc()
        raise HTTPException(400, str(e)) from e
    try:
        resultado = ejecutar_rag(datos)
        M.CONSULTAS.labels("exito", datos.prompt).inc()
        return resultado
    except FileNotFoundError as e:
        M.CONSULTAS.labels("error", datos.prompt).inc()
        raise HTTPException(409, str(e)) from e
    except Exception as error:  # noqa: BLE001
        M.CONSULTAS.labels("error", datos.prompt).inc()
        raise HTTPException(status_code=500, detail=str(error)) from error
    finally:
        M.DURACION_TOTAL.observe(time.perf_counter() - inicio)


@app.get("/metrics")
def metrics():
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)
