"""Ollama simulado: embeddings por hashing de palabras y un 'LLM' que cita el primer fragmento."""
import hashlib
import os
import re
import sys
import unicodedata
from pathlib import Path

import numpy as np
import pytest

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "app"))
os.environ.setdefault("RUTA_CATALOGO", str(RAIZ / "corpus" / "catalogo.csv"))
os.environ.setdefault("RUTA_PROMPTS", str(RAIZ / "prompts"))
os.environ.setdefault("MLFLOW_TRACKING_URI", "sqlite:////tmp/mlflow_pruebas_rag.db")
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

DIM = 512


def vector_falso(texto: str) -> list[float]:
    t = unicodedata.normalize("NFKD", texto.lower())
    t = "".join(c for c in t if not unicodedata.combining(c))
    v = np.zeros(DIM)
    for w in re.findall(r"[a-z0-9]{3,}", t):
        v[int(hashlib.md5(w.encode()).hexdigest(), 16) % DIM] += 1
    return v.tolist()


class Resp:
    status_code = 200
    text = ""

    def __init__(self, data):
        self._d = data

    def raise_for_status(self):
        pass

    def json(self):
        return self._d


def post_falso(url, json=None, timeout=None):
    if url.endswith("/api/embed"):
        entradas = json["input"] if isinstance(json["input"], list) else [json["input"]]
        return Resp({"embeddings": [vector_falso(x) for x in entradas]})
    if url.endswith("/api/generate"):
        m = re.search(r"\[(\d+), p\.(\d+)\]", json["prompt"])
        pregunta = json["prompt"].split("PREGUNTA:")[1]
        if "mundial" in pregunta.lower():
            texto = "No encuentro información suficiente en la bibliografía."
        else:
            texto = f"Según el artículo, se usa un filtro de Kalman [{m.group(1)}, p.{m.group(2)}]. Ver también [99, p.1]."
        return Resp({"response": texto, "prompt_eval_count": len(json["prompt"]) // 4, "eval_count": 30,
                     "total_duration": 2e9, "eval_duration": 1.5e9, "load_duration": 1e8})
    raise AssertionError(url)


def get_falso(url, timeout=None):
    return Resp({"models": [{"name": "qwen2.5:3b"}, {"name": "bge-m3:latest"}]})


@pytest.fixture
def ollama_falso(monkeypatch):
    import requests
    monkeypatch.setattr(requests, "post", post_falso)
    monkeypatch.setattr(requests, "get", get_falso)


@pytest.fixture
def corpus_mini(tmp_path, monkeypatch):
    """Índice construido con tres 'artículos' de texto (sin PDFs)."""
    import config
    import rag
    docs = [
        {"id": "22", "referencia": "Bewley et al. (2016)", "titulo": "SORT", "paginas": [
            {"pagina": 1, "texto": "SORT uses a Kalman filter for motion prediction and the Hungarian algorithm "
                                   "for data association between detections and tracks."}]},
        {"id": "30", "referencia": "Bernardin y Stiefelhagen (2008)", "titulo": "CLEAR MOT", "paginas": [
            {"pagina": 2, "texto": "We introduce two metrics, MOTA multiple object tracking accuracy and MOTP "
                                   "multiple object tracking precision."}]},
        {"id": "33", "referencia": "Bocarejo et al. (BID)", "titulo": "Tarificación", "paginas": [
            {"pagina": 5, "texto": "La tarificación por congestión se analiza para Bogotá, Ciudad de México y Santiago."}]},
    ]
    monkeypatch.setattr(config, "RUTA_INDICE", tmp_path / "indice")
    monkeypatch.setattr(rag, "leer_corpus", lambda *a, **k: (docs, {"documentos": 3, "paginas": 3,
                                                                     "omitidos": [], "errores": []}))
    rag._cache.clear()
    return tmp_path / "indice"
