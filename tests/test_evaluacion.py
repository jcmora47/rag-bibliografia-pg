import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evaluacion"))
import evaluar  # noqa: E402


def r(respuesta, fuentes, citas, abst=False):
    return {"respuesta": respuesta, "fuentes": [{"doc_id": f, "similitud": 0.7} for f in fuentes],
            "citas": [{"doc_id": c} for c in citas], "citas_invalidas": [], "abstencion": abst,
            "tokens_entrada": 100, "tokens_salida": 20, "duracion_total": 3.0, "error": ""}


def test_preguntas_bien_formadas():
    ps = evaluar.cargar_preguntas()
    assert len(ps) == 18
    assert all(p["fuentes"] and p["conceptos"] for p in ps if p["tipo"] == "corpus")
    assert all(not p["fuentes"] for p in ps if p["tipo"] == "fuera")


def test_csv_sin_columnas_extra_y_patrones_validos():
    import csv
    import re
    with open(evaluar.AQUI / "preguntas.csv", encoding="utf-8", newline="") as f:
        filas = list(csv.DictReader(f))
    assert all(None not in fila for fila in filas), "hay comas sin comillas en preguntas.csv"
    for p in evaluar.cargar_preguntas():
        for c in p["conceptos"]:
            re.compile(evaluar.normalizar(c))


def test_puntuar_pregunta_del_corpus():
    p = {"id": "1", "tipo": "corpus", "fuentes": ["22"], "conceptos": ["kalman", "hungar"]}
    f = evaluar.puntuar(p, r("Usa un filtro de Kalman y el método húngaro [22, p.1]", ["30", "22"], ["22"]))
    assert f["hit"] and f["rr"] == 0.5 and f["cobertura"] == 1.0 and f["cita_correcta"]
    f2 = evaluar.puntuar(p, r("Usa Kalman", ["30"], []))
    assert not f2["hit"] and f2["cobertura"] == 0.5 and f2["sin_cita"]


def test_puntuar_fuera_del_corpus_y_agregar():
    pf = {"id": "16", "tipo": "fuera", "fuentes": [], "conceptos": []}
    pc = {"id": "1", "tipo": "corpus", "fuentes": ["22"], "conceptos": ["kalman"]}
    filas = [evaluar.puntuar(pf, r("No encuentro información suficiente", ["1"], [], abst=True)),
             evaluar.puntuar(pc, r("Kalman [22]", ["22"], ["22"]))]
    m = evaluar.agregar(filas)
    assert m["abstencion_correcta"] == 1.0 and m["hit_at_k"] == 1.0 and m["mrr"] == 1.0
    assert m["latencia_media_s"] == 3.0


def test_csv_de_respuestas_con_filas_mixtas(tmp_path):
    import csv
    filas = [{"id": "1", "hit": True, "cobertura": 1.0}, {"id": "16", "abstencion_correcta": True}]
    evaluar.escribir_respuestas(tmp_path / "r.csv", filas)
    leidas = list(csv.DictReader(open(tmp_path / "r.csv", encoding="utf-8")))
    assert leidas[1]["abstencion_correcta"] == "True" and leidas[1]["hit"] == ""


def test_error_de_api_no_detiene_la_evaluacion(monkeypatch):
    class R:
        status_code = 500
        text = "Ollama respondió 500"
    monkeypatch.setattr(evaluar.requests, "post", lambda *a, **k: R())
    monkeypatch.setattr(evaluar.time, "sleep", lambda s: None)
    res = evaluar.preguntar("x", "v2", 4, 0.0)
    assert res["error"].startswith("HTTP 500")
    p = {"id": "1", "tipo": "corpus", "fuentes": ["22"], "conceptos": ["kalman"]}
    f = evaluar.puntuar(p, res)
    assert f["error"] and not f["hit"]
    assert evaluar.agregar([f])["errores"] == 1.0
