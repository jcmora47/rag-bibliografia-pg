"""Configuración por variables de entorno (valores por defecto pensados para Docker Compose)."""

import os
from pathlib import Path

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
EXPERIMENTO_TRAZAS = os.getenv("EXPERIMENTO_TRAZAS", "rag_bibliografia_trazas")

MODELO_LLM = os.getenv("MODELO_LLM", "qwen2.5:3b")
# bge-m3 es multilingüe (preguntas en español, artículos en inglés). nomic-embed-text, el de la guía,
# está entrenado solo en inglés: sirve como línea base para comparar.
MODELO_EMBEDDING = os.getenv("MODELO_EMBEDDING", "bge-m3")
PROMPT_POR_DEFECTO = os.getenv("PROMPT_POR_DEFECTO", "v2")

RUTA_ARTICULOS = Path(os.getenv("RUTA_ARTICULOS", "/articulos"))   # PDFs (solo lectura, fuera de git)
RUTA_CATALOGO = Path(os.getenv("RUTA_CATALOGO", "/proyecto/corpus/catalogo.csv"))
RUTA_PROMPTS = Path(os.getenv("RUTA_PROMPTS", "/proyecto/prompts"))
RUTA_INDICE = Path(os.getenv("RUTA_INDICE", "/datos/indice"))

TAMANO_FRAGMENTO = int(os.getenv("TAMANO_FRAGMENTO", "1000"))      # caracteres
SOLAPE_FRAGMENTO = int(os.getenv("SOLAPE_FRAGMENTO", "150"))
LOTE_EMBEDDINGS = int(os.getenv("LOTE_EMBEDDINGS", "32"))
# Antepone "referencia — título" a cada fragmento antes de calcular su embedding (contextual retrieval).
# Así un fragmento del artículo original de SORT "sabe" que es de SORT. Requiere reindexar al cambiarlo.
ENCABEZADO_EN_EMBEDDING = os.getenv("ENCABEZADO_EN_EMBEDDING", "true").lower() == "true"
