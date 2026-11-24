"""RAG sobre la bibliografía del proyecto de grado.

Indexación:  PDF -> texto por página -> fragmentos con solape -> embeddings (Ollama) -> índice en disco
Consulta:    pregunta -> embedding -> similitud coseno -> top_k fragmentos (con artículo y página)

Cada fragmento conserva el id del artículo y la página, para que el LLM pueda citar [id, p.N]
y para que la evaluación verifique si recuperó el artículo correcto.
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
import time
import unicodedata
from datetime import datetime, timezone
from pathlib import Path

import mlflow
import numpy as np
import requests

import config

def prefijos(modelo: str | None = None) -> tuple[str, str]:
    """nomic-embed-text exige prefijos distintos para documentos y consultas; bge-m3 no usa prefijos."""
    modelo = modelo or config.MODELO_EMBEDDING
    return ("search_document: ", "search_query: ") if "nomic" in modelo else ("", "")


def ruta_indice_activa(base: Path | None = None) -> Path:
    """Un índice por modelo de embeddings: cambiar de modelo no borra el índice anterior."""
    base = base or config.RUTA_INDICE
    return base / re.sub(r"[^a-zA-Z0-9.-]+", "_", config.MODELO_EMBEDDING)


# --------------------------------------------------------------------------- catálogo
def cargar_catalogo(ruta: Path = None) -> dict[str, dict]:
    ruta = ruta or config.RUTA_CATALOGO
    with open(ruta, encoding="utf-8", newline="") as f:
        return {fila["id"]: fila for fila in csv.DictReader(f)}


def id_desde_archivo(nombre: str) -> str | None:
    """'22. Simple_online...pdf' -> '22'  |  '2, Monitorización...pdf' -> '2'"""
    m = re.match(r"^\s*(\d+)\s*[.,]", nombre)
    return m.group(1) if m else None


# --------------------------------------------------------------------------- lectura de PDFs
def limpiar_texto(texto: str) -> str:
    texto = unicodedata.normalize("NFKC", texto)
    texto = re.sub(r"-\n(?=[a-záéíóúñ])", "", texto)        # une palabras cortadas por guion
    texto = re.sub(r"[ \t]+", " ", texto)
    texto = re.sub(r"\n{2,}", "\n", texto)
    return texto.strip()


def leer_pdf(ruta: Path) -> list[dict]:
    """Lista de páginas {pagina, texto}. Páginas sin texto (escaneadas) se omiten."""
    from pypdf import PdfReader

    paginas = []
    for n, pagina in enumerate(PdfReader(str(ruta)).pages, start=1):
        texto = limpiar_texto(pagina.extract_text() or "")
        if len(texto) > 50:
            paginas.append({"pagina": n, "texto": texto})
    return paginas


def leer_corpus(ruta_articulos: Path = None, catalogo: dict | None = None) -> tuple[list[dict], dict]:
    """Lee los PDFs incluidos en el catálogo. Devuelve (documentos, resumen)."""
    ruta_articulos = ruta_articulos or config.RUTA_ARTICULOS
    catalogo = catalogo if catalogo is not None else cargar_catalogo()
    documentos, omitidos, errores, huellas = [], [], [], {}
    for archivo in sorted(ruta_articulos.glob("*.pdf"), key=lambda p: int(id_desde_archivo(p.name) or 0)):
        doc_id = id_desde_archivo(archivo.name)
        fila = catalogo.get(doc_id)
        if fila is None or fila.get("incluir", "si").strip().lower() != "si":
            omitidos.append(archivo.name)
            continue
        try:
            paginas = leer_pdf(archivo)
        except Exception as e:  # PDF dañado: se reporta y se sigue
            errores.append(f"{archivo.name}: {e}")
            continue
        # duplicados por contenido (p. ej. el mismo artículo descargado dos veces)
        huella = hashlib.sha1(" ".join(p["texto"] for p in paginas)[:5000].encode()).hexdigest()
        if huella in huellas:
            omitidos.append(f"{archivo.name} (duplicado de {huellas[huella]})")
            continue
        huellas[huella] = doc_id
        documentos.append({"id": doc_id, "archivo": archivo.name, "referencia": fila["referencia"],
                           "titulo": fila["titulo"], "paginas": paginas})
    resumen = {"documentos": len(documentos), "omitidos": omitidos, "errores": errores,
               "paginas": sum(len(d["paginas"]) for d in documentos)}
    return documentos, resumen


# --------------------------------------------------------------------------- fragmentación
def dividir_texto(texto: str, tamano: int = None, solape: int = None) -> list[str]:
    """Fragmentos de hasta `tamano` caracteres con `solape`, cortando en espacios cuando es posible."""
    tamano = tamano or config.TAMANO_FRAGMENTO
    solape = config.SOLAPE_FRAGMENTO if solape is None else solape
    if tamano <= solape:
        raise ValueError("El tamaño debe superar el solape")
    fragmentos, inicio = [], 0
    while inicio < len(texto):
        fin = min(inicio + tamano, len(texto))
        if fin < len(texto):
            corte = texto.rfind(" ", inicio + tamano // 2, fin)
            fin = corte if corte > 0 else fin
        fragmentos.append(texto[inicio:fin].strip())
        if fin == len(texto):
            break
        inicio = max(fin - solape, inicio + 1)
    return [f for f in fragmentos if f]


def fragmentar(documentos: list[dict], tamano: int = None, solape: int = None) -> list[dict]:
    salida = []
    for doc in documentos:
        for pag in doc["paginas"]:
            for k, texto in enumerate(dividir_texto(pag["texto"], tamano, solape)):
                salida.append({"doc_id": doc["id"], "referencia": doc["referencia"], "titulo": doc["titulo"],
                               "pagina": pag["pagina"], "fragmento": k + 1, "texto": texto})
    return salida


# --------------------------------------------------------------------------- embeddings
def texto_para_embedding(fragmento: dict, con_encabezado: bool | None = None) -> str:
    """Texto que se convierte en vector. El texto mostrado al LLM no cambia."""
    con_encabezado = config.ENCABEZADO_EN_EMBEDDING if con_encabezado is None else con_encabezado
    if not con_encabezado:
        return fragmento["texto"]
    return f"{fragmento['referencia']} — {fragmento['titulo']}\n{fragmento['texto']}"


def crear_embeddings(textos: list[str], prefijo: str = "") -> np.ndarray:
    """Embeddings normalizados (norma 1) en lotes, vía /api/embed de Ollama."""
    vectores = []
    for i in range(0, len(textos), config.LOTE_EMBEDDINGS):
        lote = [prefijo + t for t in textos[i:i + config.LOTE_EMBEDDINGS]]
        r = requests.post(f"{config.OLLAMA_URL}/api/embed",
                          json={"model": config.MODELO_EMBEDDING, "input": lote}, timeout=600)
        r.raise_for_status()
        vectores.extend(r.json()["embeddings"])
    m = np.asarray(vectores, dtype=np.float32)
    normas = np.linalg.norm(m, axis=1, keepdims=True)
    normas[normas == 0] = 1.0
    return m / normas


# --------------------------------------------------------------------------- índice
def indexar(ruta_indice: Path = None, tamano: int = None, solape: int = None) -> dict:
    ruta_indice = ruta_indice or ruta_indice_activa()
    t0 = time.perf_counter()
    documentos, resumen = leer_corpus()
    if not documentos:
        raise FileNotFoundError(f"No hay PDFs del catálogo en {config.RUTA_ARTICULOS}")
    fragmentos = fragmentar(documentos, tamano, solape)
    t1 = time.perf_counter()
    vectores = crear_embeddings([texto_para_embedding(f) for f in fragmentos], prefijos()[0])
    ruta_indice.mkdir(parents=True, exist_ok=True)
    np.save(ruta_indice / "embeddings.npy", vectores)
    (ruta_indice / "fragmentos.json").write_text(json.dumps(fragmentos, ensure_ascii=False), encoding="utf-8")
    manifiesto = {
        "creado": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "modelo_embedding": config.MODELO_EMBEDDING,
        "encabezado_en_embedding": config.ENCABEZADO_EN_EMBEDDING,
        "tamano_fragmento": tamano or config.TAMANO_FRAGMENTO,
        "solape": config.SOLAPE_FRAGMENTO if solape is None else solape,
        "documentos": resumen["documentos"], "paginas": resumen["paginas"], "fragmentos": len(fragmentos),
        "dimension": int(vectores.shape[1]), "omitidos": resumen["omitidos"], "errores": resumen["errores"],
        "segundos_lectura": round(t1 - t0, 1), "segundos_embeddings": round(time.perf_counter() - t1, 1),
    }
    (ruta_indice / "manifiesto.json").write_text(json.dumps(manifiesto, ensure_ascii=False, indent=2),
                                                 encoding="utf-8")
    _cache.clear()
    return manifiesto


_cache: dict = {}


def cargar_indice(ruta_indice: Path = None) -> tuple[np.ndarray, list[dict], dict]:
    ruta_indice = ruta_indice or ruta_indice_activa()
    marca = (ruta_indice / "embeddings.npy").stat().st_mtime if (ruta_indice / "embeddings.npy").exists() else None
    if marca is None:
        raise FileNotFoundError("Primero debes indexar la bibliografía (POST /indexar)")
    if _cache.get("marca") != marca or _cache.get("ruta") != ruta_indice:
        _cache.update(marca=marca, ruta=ruta_indice,
                      vectores=np.load(ruta_indice / "embeddings.npy"),
                      fragmentos=json.loads((ruta_indice / "fragmentos.json").read_text(encoding="utf-8")),
                      manifiesto=json.loads((ruta_indice / "manifiesto.json").read_text(encoding="utf-8")))
    return _cache["vectores"], _cache["fragmentos"], _cache["manifiesto"]


@mlflow.trace(name="recuperar_fragmentos", span_type="RETRIEVER")
def recuperar(pregunta: str, top_k: int = 4) -> dict:
    inicio = time.perf_counter()
    vectores, fragmentos, _ = cargar_indice()
    q = crear_embeddings([pregunta], prefijos()[1])[0]
    similitudes = vectores @ q
    orden = np.argsort(-similitudes)[:top_k]
    resultados = [{**{k: fragmentos[i][k] for k in ("doc_id", "referencia", "titulo", "pagina", "texto")},
                   "similitud": round(float(similitudes[i]), 4)} for i in orden]
    return {"fragmentos": resultados, "tiempo_recuperacion": time.perf_counter() - inicio}
