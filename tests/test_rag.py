import os
from pathlib import Path

import pytest

import prompts
import rag


def test_id_desde_archivo():
    assert rag.id_desde_archivo("22. Simple_online.pdf") == "22"
    assert rag.id_desde_archivo("2, Monitorización del tráfico.pdf") == "2"
    assert rag.id_desde_archivo("34.  a region based.pdf") == "34"
    assert rag.id_desde_archivo("sin_numero.pdf") is None


def test_dividir_texto_respeta_tamano_y_solape():
    texto = " ".join(f"palabra{i}" for i in range(400))
    frags = rag.dividir_texto(texto, 300, 50)
    assert all(len(f) <= 300 for f in frags)
    assert len(frags) > 5
    assert frags[0][-30:].split()[-1] in frags[1]          # hay solape
    with pytest.raises(ValueError):
        rag.dividir_texto(texto, 50, 50)


def test_limpiar_texto_une_guiones():
    assert rag.limpiar_texto("detec-\nción  de   vehículos") == "detección de vehículos"


def test_catalogo_excluye_duplicado_y_manual():
    cat = rag.cargar_catalogo()
    assert len(cat) == 38
    assert cat["13"]["incluir"] == "no" and cat["27"]["incluir"] == "no"


def test_prompts_versionados():
    assert {"v1", "v2"} <= set(prompts.disponibles())
    v2 = prompts.cargar("v2")
    assert v2["version"] == "v2" and len(v2["huella"]) == 12
    assert "{contexto}" in v2["plantilla"] and "{pregunta}" in v2["plantilla"]
    with pytest.raises(ValueError):
        prompts.cargar("v99")


def test_analisis_de_citas_y_abstencion():
    frags = [{"doc_id": "22"}, {"doc_id": "23"}]
    a = prompts.analizar_respuesta("Usa Kalman [22, p.1] y apariencia [23]. Inventado [7, p.2].", frags)
    assert [c["doc_id"] for c in a["citas"]] == ["22", "23", "7"]
    assert a["citas"][0]["pagina"] == 1 and a["citas"][1]["pagina"] is None
    assert [c["doc_id"] for c in a["citas_invalidas"]] == ["7"]
    assert not a["abstencion"]
    assert prompts.analizar_respuesta("No encuentro información suficiente en la bibliografía.", frags)["abstencion"]


def test_indexar_y_recuperar(ollama_falso, corpus_mini):
    man = rag.indexar()
    assert man["documentos"] == 3 and man["fragmentos"] == 3
    assert list(corpus_mini.glob("*/embeddings.npy"))
    r = rag.recuperar("Kalman filter Hungarian algorithm", top_k=2)
    assert r["fragmentos"][0]["doc_id"] == "22"
    assert r["fragmentos"][0]["similitud"] >= r["fragmentos"][1]["similitud"]


def test_un_indice_por_modelo_y_prefijos(monkeypatch):
    import config
    monkeypatch.setattr(config, "MODELO_EMBEDDING", "nomic-embed-text")
    assert rag.ruta_indice_activa().name == "nomic-embed-text"
    assert rag.prefijos() == ("search_document: ", "search_query: ")
    monkeypatch.setattr(config, "MODELO_EMBEDDING", "bge-m3")
    assert rag.ruta_indice_activa().name == "bge-m3" and rag.prefijos() == ("", "")


def test_encabezado_en_embedding():
    f = {"referencia": "Bewley et al. (2016)", "titulo": "SORT", "texto": "Kalman"}
    assert rag.texto_para_embedding(f, True).startswith("Bewley et al. (2016) — SORT")
    assert rag.texto_para_embedding(f, False) == "Kalman"


def test_recuperar_sin_indice(tmp_path, monkeypatch):
    import config
    monkeypatch.setattr(config, "RUTA_INDICE", tmp_path / "vacio")
    rag._cache.clear()
    with pytest.raises(FileNotFoundError):
        rag.recuperar("x")


ARTICULOS = Path(os.getenv("ARTICULOS_PRUEBA", "/mnt/user-data/uploads/19. Proyecto de grado MLOps/01. Artículos Académincos"))


@pytest.mark.skipif(not ARTICULOS.exists(), reason="PDFs reales no disponibles")
def test_lectura_corpus_real():
    docs, res = rag.leer_corpus(ARTICULOS)
    ids = {d["id"] for d in docs}
    assert "13" not in ids and "27" not in ids              # duplicado y manual excluidos
    assert {"22", "23", "30", "32", "33"} <= ids
    assert res["documentos"] >= 35 and not res["errores"]
    frags = rag.fragmentar(docs)
    assert all(len(f["texto"]) <= 1000 for f in frags)
