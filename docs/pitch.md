# Pitch — Laboratorio LLMOps (≈ 3 minutos)

## 1. El problema (30 s)

Mi proyecto de grado se apoya en 36 artículos, casi todos en inglés: detectores (YOLO), trackers (SORT, DeepSORT, BoT-SORT), métricas de seguimiento (MOTA, IDF1, HOTA) y métricas de concordancia (Bland–Altman, Lin, TOST). Al escribir el marco teórico, la pregunta siempre es la misma: *¿en qué artículo y en qué página estaba eso?*

Un chatbot genérico responde rápido, pero no cita, o peor: **inventa la fuente**.

## 2. La solución (45 s)

Un asistente RAG **100 % local**: Ollama, sin enviar los artículos a ningún proveedor externo. Responde en español sobre artículos en inglés y **cita artículo y página** `[id, p.N]`.

*Demostración en Swagger:* "¿Qué técnicas usa SORT para predecir el movimiento y asociar las detecciones?" → "filtro de Kalman y algoritmo húngaro **[22, p.1]**".

## 3. Lo que lo hace LLMOps y no solo un chatbot (60 s)

| Pregunta operativa | Respuesta del sistema |
|---|---|
| ¿Qué leyó antes de responder? | Traza en **MLflow**: recuperación → generación, con los fragmentos y su similitud |
| ¿Cuánto cuesta y cuánto tarda? | Tokens, tokens/s y latencia p95 en **Grafana** |
| ¿Se inventa fuentes? | Métrica `rag_citas_invalidas_total`: citas a artículos que no se recuperaron |
| ¿Qué pasa si cambio el prompt? | Prompts **versionados** con huella: v1 contra v2 en la misma tabla |
| ¿Funciona de verdad? | **Evaluación sistemática**: 18 preguntas de referencia, 4 configuraciones, todo en MLflow |

## 4. Hallazgos (30 s) — *completar con los números de tus corridas*

- **Embeddings:** el modelo de la guía (`nomic-embed-text`) está entrenado solo en inglés. Con preguntas en español, hit@4 = ___; con `bge-m3`, que es multilingüe, hit@4 = ___. *Como referencia, un buscador léxico (BM25) puso el artículo correcto entre sus 4 primeros resultados en solo 3 de 15 preguntas.*
- **Contexto:** pasar de `top_k` 1 a 8 multiplica los tokens de entrada por ~7 (≈ 300 → ≈ 2.200) y el hit@k sube de ___ a ___.
- **Prompt:** con v2, la cita correcta pasa de ___ a ___, y la abstención en preguntas fuera de la bibliografía pasa de ___ a ___.

## 5. Cierre (15 s)

Ejecutar un LLM es fácil. **Operarlo** es saber qué leyó, cuánto costó, si inventó y si la siguiente versión es mejor que la anterior, con evidencia y no con impresiones. Y de paso, ya tengo un asistente que me ayuda a escribir el marco teórico de mi tesis.
