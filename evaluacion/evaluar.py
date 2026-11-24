"""Evaluación sistemática del RAG con preguntas de referencia, registrada en MLflow.

Para cada configuración de configuraciones.yaml (prompt × top_k) ejecuta todas las preguntas
contra la API y calcula métricas automáticas:

  Recuperación  hit@k   el artículo esperado está entre los fragmentos recuperados
                MRR     1 / posición del primer fragmento del artículo esperado
  Respuesta     cobertura_conceptos   fracción de conceptos esperados presentes en la respuesta
                cita_correcta         cita al artículo esperado
                citas_invalidas       citas a artículos que no se recuperaron (alucinación de fuente)
                sin_cita              responde sin abstenerse y sin citar
  Abstención    abstencion_correcta   en preguntas fuera de la bibliografía, se abstiene
                abstencion_indebida   en preguntas de la bibliografía, se abstiene
  Costo         tokens de entrada/salida, latencia media y p95

Cada configuración queda como un run del experimento `evaluacion_rag_bibliografia`, con la
tabla de respuestas como artefacto, para compararlas en la interfaz de MLflow.

Uso (dentro del contenedor de la API, que ya tiene las dependencias):
    docker compose exec api python /proyecto/evaluacion/evaluar.py
    docker compose exec api python /proyecto/evaluacion/evaluar.py --solo citas_v2_k4 --limite 5
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import statistics
import tempfile
import time
import unicodedata
from pathlib import Path

import requests
import yaml

AQUI = Path(__file__).resolve().parent
API = os.getenv("API_URL", "http://localhost:8000")
EXPERIMENTO = os.getenv("EXPERIMENTO_EVALUACION", "evaluacion_rag_bibliografia")


def normalizar(texto: str) -> str:
    t = unicodedata.normalize("NFKD", texto.lower())
    return "".join(c for c in t if not unicodedata.combining(c))


def cargar_preguntas(ruta: Path = AQUI / "preguntas.csv") -> list[dict]:
    with open(ruta, encoding="utf-8", newline="") as f:
        filas = list(csv.DictReader(f))
    for p in filas:
        p["fuentes"] = [x for x in p["fuentes_esperadas"].split("|") if x]
        p["conceptos"] = [c for c in p["conceptos_esperados"].split(";") if c]
    return filas


# ------------------------------------------------------------------ métricas por pregunta
def puntuar(pregunta: dict, r: dict) -> dict:
    recuperados = [f["doc_id"] for f in r["fuentes"]]
    citados = {c["doc_id"] for c in r["citas"]}
    texto = normalizar(r["respuesta"])
    fila = {"id": pregunta["id"], "tipo": pregunta["tipo"], "abstencion": r["abstencion"],
            "n_citas": len(r["citas"]), "citas_invalidas": len(r["citas_invalidas"]),
            "tokens_entrada": r["tokens_entrada"], "tokens_salida": r["tokens_salida"],
            "duracion": r["duracion_total"], "similitud_max": max((f["similitud"] for f in r["fuentes"]), default=0),
            "error": bool(r.get("error"))}
    if pregunta["tipo"] == "corpus":
        pos = next((i + 1 for i, d in enumerate(recuperados) if d in pregunta["fuentes"]), None)
        presentes = [bool(re.search(normalizar(c), texto)) for c in pregunta["conceptos"]]
        fila.update(hit=pos is not None, rr=1 / pos if pos else 0.0,
                    cobertura=sum(presentes) / len(presentes) if presentes else None,
                    cita_correcta=bool(citados & set(pregunta["fuentes"])),
                    sin_cita=(not r["abstencion"] and not r["citas"]),
                    abstencion_indebida=r["abstencion"])
    else:
        fila.update(abstencion_correcta=r["abstencion"])
    return fila


def agregar(filas: list[dict]) -> dict:
    corp = [f for f in filas if f["tipo"] == "corpus"]
    fuera = [f for f in filas if f["tipo"] == "fuera"]
    media = lambda xs: float(statistics.fmean(xs)) if xs else 0.0  # noqa: E731
    dur = sorted(f["duracion"] for f in filas if not f["error"])
    return {
        "hit_at_k": media([f["hit"] for f in corp]),
        "mrr": media([f["rr"] for f in corp]),
        "cobertura_conceptos": media([f["cobertura"] for f in corp if f["cobertura"] is not None]),
        "cita_correcta": media([f["cita_correcta"] for f in corp]),
        "respuestas_sin_cita": media([f["sin_cita"] for f in corp]),
        "abstencion_indebida": media([f["abstencion_indebida"] for f in corp]),
        "abstencion_correcta": media([f["abstencion_correcta"] for f in fuera]),
        "citas_invalidas_total": float(sum(f["citas_invalidas"] for f in filas)),
        "tokens_entrada_medio": media([f["tokens_entrada"] for f in filas]),
        "tokens_salida_medio": media([f["tokens_salida"] for f in filas]),
        "errores": float(sum(f["error"] for f in filas)),
        "latencia_media_s": media(dur),
        "latencia_p95_s": dur[min(len(dur) - 1, int(0.95 * len(dur)))] if dur else 0.0,
    }


def escribir_respuestas(ruta: Path, respuestas: list[dict]) -> None:
    """CSV con la unión de columnas: las preguntas dentro y fuera de la bibliografía tienen campos distintos."""
    columnas = list(dict.fromkeys(k for r in respuestas for k in r))
    with open(ruta, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=columnas, restval="")
        w.writeheader()
        w.writerows(respuestas)


# ------------------------------------------------------------------ ejecución
def preguntar(pregunta: str, prompt: str, top_k: int, temperatura: float, intentos: int = 2) -> dict:
    """Llama a la API; reintenta una vez. Si falla, devuelve un resultado vacío marcado con 'error'."""
    detalle = ""
    for intento in range(intentos):
        t0 = time.perf_counter()
        try:
            r = requests.post(f"{API}/preguntar", json={"pregunta": pregunta, "prompt": prompt, "top_k": top_k,
                                                        "temperatura": temperatura}, timeout=900)
            if r.status_code == 200:
                d = r.json()
                d["duracion_total"] = time.perf_counter() - t0
                d["error"] = ""
                return d
            detalle = f"HTTP {r.status_code}: {r.text[:300]}"
        except requests.RequestException as e:
            detalle = str(e)
        print(f"    ! intento {intento + 1} falló: {detalle}")
        time.sleep(3)
    return {"respuesta": "", "fuentes": [], "citas": [], "citas_invalidas": [], "abstencion": False,
            "tokens_entrada": 0, "tokens_salida": 0, "duracion_total": 0.0, "error": detalle}


def evaluar_configuracion(cfg: dict, preguntas: list[dict], temperatura: float, mlflow) -> dict:
    filas, respuestas = [], []
    for p in preguntas:
        r = preguntar(p["pregunta"], cfg["prompt"], cfg["top_k"], temperatura)
        f = puntuar(p, r)
        filas.append(f)
        respuestas.append({**f, "pregunta": p["pregunta"], "respuesta": r["respuesta"], "detalle_error": r["error"],
                           "recuperados": ",".join(x["doc_id"] for x in r["fuentes"]),
                           "esperados": "|".join(p["fuentes"])})
        print(f"  [{cfg['nombre']}] P{p['id']:>2} hit={f.get('hit', '-')!s:5} "
              f"cita={f.get('cita_correcta', '-')!s:5} abst={f['abstencion']!s:5} {f['duracion']:.1f}s")
    m = agregar(filas)
    with mlflow.start_run(run_name=cfg["nombre"]):
        salud = requests.get(f"{API}/health", timeout=10).json()
        mlflow.log_params({"prompt": cfg["prompt"], "top_k": cfg["top_k"], "temperatura": temperatura,
                           "modelo_llm": salud.get("modelo_llm"), "modelo_embedding": salud.get("modelo_embedding"),
                           "preguntas": len(preguntas)})
        indice = salud.get("indice")
        if isinstance(indice, dict):
            mlflow.log_params({"indice_creado": indice["creado"], "indice_fragmentos": indice["fragmentos"],
                               "encabezado_en_embedding": indice.get("encabezado_en_embedding")})
        mlflow.log_metrics(m)
        with tempfile.TemporaryDirectory() as tmp:
            ruta = Path(tmp) / f"respuestas_{cfg['nombre']}.csv"
            escribir_respuestas(ruta, respuestas)
            mlflow.log_artifact(str(ruta))
    return m


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--solo", nargs="*", help="Nombres de configuraciones a correr")
    ap.add_argument("--limite", type=int, help="Usar solo las primeras N preguntas (prueba rápida)")
    args = ap.parse_args()

    import mlflow

    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000"))
    mlflow.set_experiment(EXPERIMENTO)
    conf = yaml.safe_load((AQUI / "configuraciones.yaml").read_text(encoding="utf-8"))
    preguntas = cargar_preguntas()
    if args.limite:
        preguntas = preguntas[:args.limite]
    resumen = {}
    for cfg in conf["configuraciones"]:
        if args.solo and cfg["nombre"] not in args.solo:
            continue
        print(f"\n=== {cfg['nombre']} (prompt {cfg['prompt']}, top_k {cfg['top_k']})")
        resumen[cfg["nombre"]] = evaluar_configuracion(cfg, preguntas, conf.get("temperatura", 0.0), mlflow)
    print("\n" + json.dumps(resumen, indent=2, ensure_ascii=False))
    salida = Path(os.getenv("RUTA_RESULTADOS", "/datos/resultados_evaluacion.json"))
    salida.parent.mkdir(parents=True, exist_ok=True)
    salida.write_text(json.dumps(resumen, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Resumen guardado en {salida}. Compara los runs en MLflow -> experimento '{EXPERIMENTO}'.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
