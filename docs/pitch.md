# Pitch — Laboratorio LLMOps (≈ 3,5 minutos)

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

## 4. Hallazgos medidos (40 s)

18 preguntas de referencia × 4 configuraciones, `qwen2.5:7b` + `bge-m3` en una RTX 3070 Laptop. Todo queda en MLflow.

| Configuración | hit@k | Cita al artículo correcto | Cobertura de conceptos | Tokens de entrada | Latencia media |
|---|---|---|---|---|---|
| Prompt de la guía (v1), k=4 | 100 % | **0 %** | 88 % | 1.341 | 3,9 s |
| **Prompt v2, k=4** | **100 %** | **100 %** | 83 % | 1.481 | **2,3 s** |
| Prompt v2, k=1 | 93 % | 67 % | 51 % | 569 | 1,6 s |
| Prompt v2, k=8 | 100 % | 100 % | 87 % | 2.728 | 7,0 s |

- **El prompt decide la trazabilidad.** Mismo modelo, mismos datos: con el prompt de la guía, el 93 % de las respuestas **no citan nada**; con v2, el 100 % cita el artículo correcto. Además responde más corto (117 → 70 tokens) y más rápido.
- **Hay un punto óptimo de contexto.** Con k=1 se pierden conceptos (51 %) y el asistente se niega a responder preguntas que sí podía responder (20 % de abstención indebida). Con k=8 la calidad es la misma que con k=4, pero cuesta **+84 % de tokens y 3 veces la latencia**. Elegimos **k=4**.
- **Lo que mide, mejora.** En la primera ronda, la pregunta sobre SORT recuperaba artículos que *citan* SORT y no el original (hit@4 = 14/15). Se agregó la referencia y el título de cada artículo al embedding de sus fragmentos → **15/15**. Fue detectado y corregido con evidencia, no por intuición.
- **No inventa.** Se abstuvo en el 100 % de las preguntas fuera de la bibliografía, en todas las configuraciones. Y el validador de citas atrapó una fuente inventada en vivo (`[6, p.1]` en una pregunta sobre SORT).
- **Operación.** El arranque en frío cuesta ~59 s (carga del modelo en la GPU); con el modelo cargado, ~64 tokens/s y ~1,5 s por respuesta.

## 5. Cierre (15 s)

Ejecutar un LLM es fácil. **Operarlo** es saber qué leyó, cuánto costó, si inventó y si la siguiente versión es mejor que la anterior, con evidencia y no con impresiones. Y de paso, ya tengo un asistente que me ayuda a escribir el marco teórico de mi tesis.
