"""Métricas Prometheus (las de la guía del laboratorio + calidad de citas y abstención)."""

from prometheus_client import Counter, Gauge, Histogram

CONSULTAS = Counter("llm_consultas_total", "Cantidad de consultas procesadas", ["estado", "prompt"])
TOKENS_ENTRADA = Counter("llm_tokens_entrada_total", "Tokens de entrada reportados por Ollama", ["prompt"])
TOKENS_SALIDA = Counter("llm_tokens_salida_total", "Tokens de salida reportados por Ollama", ["prompt"])

DURACION_TOTAL = Histogram("llm_duracion_segundos", "Duración total de las consultas",
                           buckets=(0.5, 1, 2, 5, 10, 20, 30, 60, 120, 300))
DURACION_GENERACION = Histogram("llm_generacion_segundos", "Tiempo de generación del LLM",
                                buckets=(0.5, 1, 2, 5, 10, 20, 30, 60, 120, 300))
DURACION_RAG = Histogram("rag_recuperacion_segundos", "Tiempo de recuperación documental",
                         buckets=(0.01, 0.05, 0.1, 0.5, 1, 2, 5, 10))
SIMILITUD_RAG = Histogram("rag_similitud", "Similitud de los fragmentos recuperados",
                          buckets=(0, 0.2, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1))
VELOCIDAD = Histogram("llm_tokens_por_segundo", "Velocidad de generación por consulta",
                      buckets=(1, 2, 5, 10, 20, 40, 80, 160))

# LLMOps: calidad observable en producción, sin respuestas de referencia
ABSTENCIONES = Counter("rag_abstenciones_total", "Respuestas en las que el asistente declara no tener evidencia",
                       ["prompt"])
CITAS = Counter("rag_citas_total", "Citas [id, p.N] presentes en las respuestas", ["prompt"])
CITAS_INVALIDAS = Counter("rag_citas_invalidas_total",
                          "Citas a artículos que NO estaban entre los fragmentos recuperados", ["prompt"])
RESPUESTAS_SIN_CITA = Counter("rag_respuestas_sin_cita_total",
                              "Respuestas que no se abstienen y no citan ninguna fuente", ["prompt"])

INDICE_FRAGMENTOS = Gauge("rag_indice_fragmentos", "Fragmentos en el índice vigente")
INDICE_DOCUMENTOS = Gauge("rag_indice_documentos", "Artículos en el índice vigente")
