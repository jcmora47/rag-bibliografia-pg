import pytest
from fastapi.testclient import TestClient


@pytest.fixture
def cliente(ollama_falso, corpus_mini):
    import main
    with TestClient(main.app) as c:
        yield c


def test_health_sin_indice(cliente):
    h = cliente.get("/health").json()
    assert h["ollama"] == "ok" and h["faltan_modelos"] == []
    assert "no existe" in h["indice"]


def test_preguntar_sin_indice_da_409(cliente):
    assert cliente.post("/preguntar", json={"pregunta": "¿Qué es SORT?"}).status_code == 409


def test_flujo_completo(cliente):
    man = cliente.post("/indexar").json()
    assert man["documentos"] == 3
    assert len(cliente.get("/catalogo").json()["documentos"]) == 3
    r = cliente.post("/preguntar", json={"pregunta": "SORT Kalman filter Hungarian", "top_k": 2}).json()
    assert r["fuentes"][0]["doc_id"] == "22"
    assert r["prompt"] == "v2" and r["citas"][0]["doc_id"] == "22"
    assert [c["doc_id"] for c in r["citas_invalidas"]] == ["99"]       # el LLM falso inventa una fuente
    assert r["tokens_salida"] == 30 and r["tokens_por_segundo"] == 20
    a = cliente.post("/preguntar", json={"pregunta": "¿Quién ganó el mundial?", "prompt": "v1"}).json()
    assert a["abstencion"] and a["prompt"] == "v1"
    m = cliente.get("/metrics").text
    for nombre in ("llm_consultas_total", "rag_citas_invalidas_total", "rag_abstenciones_total",
                   "rag_similitud_bucket", "rag_indice_fragmentos 3.0"):
        assert nombre in m
    assert 'llm_consultas_total{estado="exito",prompt="v2"} 1.0' in m


def test_prompt_inexistente(cliente):
    cliente.post("/indexar")
    assert cliente.post("/preguntar", json={"pregunta": "algo", "prompt": "v9"}).status_code == 400
