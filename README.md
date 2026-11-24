# Laboratorio LLMOps — asistente RAG sobre la bibliografía del proyecto de grado

Laboratorio del curso **Gestión de Proyectos de IA** (MIACD-UAO). Sigue la guía *LLMOps desde cero en Windows con WSL2 y Docker*, pero en lugar de la empresa ficticia TecnoFábrica, el asistente responde preguntas sobre los **36 artículos** que sustentan el proyecto de grado [aforo-dtc-rilsa](https://github.com/jcmora47/aforo-dtc-rilsa) (detección, seguimiento y conteo vehicular; métricas de concordancia), **citando artículo y página**.

Autor: Juan Carlos Mora Segura

> ¿Qué tracker combina un filtro de Kalman con el algoritmo húngaro? ¿Cómo se calculan los límites de acuerdo de Bland–Altman? ¿Qué separa HOTA que MOTA no separa? La bibliografía responde y cita **[22, p.1]**, **[28, p.2]**, **[32, p.3]**.

## Arquitectura

```
                           ┌──────────── MLflow :5000 ─────────────┐
                           │ trazas por consulta (prompt, huella)  │
                           │ runs de evaluación (hit@k, citas…)    │
                           └──────────────▲────────────────────────┘
PDFs (solo lectura) ──► API FastAPI :8000 ─┤
corpus/catalogo.csv      /indexar          │  /api/embed (bge-m3)
prompts/v1, v2           /preguntar ───────┼──► Ollama :11434
                         /metrics          │  /api/generate (qwen2.5)
                            ▲              │
                     Prometheus :9090 ──► Grafana :3000 (dashboard aprovisionado)
```

Son los cinco servicios de la guía (`ollama`, `mlflow`, `api`, `prometheus`, `grafana`). Lo que se agregó sobre la guía:

| Agregado | Por qué importa en LLMOps |
|---|---|
| **PDF por página + catálogo** (`corpus/catalogo.csv`) | Cada fragmento sabe de qué artículo y página viene: las respuestas se pueden verificar. El catálogo excluye el duplicado (#13) y el Highway Capacity Manual (#27), que con más de 1.000 páginas dominaría la búsqueda |
| **Embeddings multilingües (`bge-m3`)** | Las preguntas están en español y 33 de los 36 artículos en inglés. `nomic-embed-text`, el modelo de la guía, solo maneja inglés; se deja como línea base para comparar. Hay un índice por modelo |
| **Prompts versionados** (`prompts/asistente_v1.yaml`, `v2`) | La versión y su huella SHA-256 viajan en cada traza y en cada evaluación. Cambiar el prompt queda tan trazado como cambiar el modelo |
| **Citas verificadas** | La API extrae las citas `[id, p.N]` y marca como *inválidas* las que apuntan a artículos que no se recuperaron (fuente alucinada) |
| **Métricas de calidad en producción** | Además de tokens y latencia: abstenciones, citas, citas inválidas y respuestas sin cita, por versión de prompt |
| **Evaluación sistemática en MLflow** (`evaluacion/`) | 18 preguntas de referencia (15 de la bibliografía + 3 fuera de ella), 4 configuraciones; cada una es un run con hit@k, MRR, cobertura de conceptos, cita correcta, abstención correcta, tokens y latencia |

## Puesta en marcha

Requisitos: WSL2, Docker Desktop y unos 10 GB libres para imágenes y modelos. Opcional: GPU NVIDIA.

```powershell
cd C:\dev
git clone https://github.com/jcmora47/rag-bibliografia-pg.git
cd rag-bibliografia-pg
copy .env.example .env          # revisa ARTICULOS_DIR: la carpeta con los PDFs
docker compose build
docker compose up -d
```

**Con GPU NVIDIA** (por ejemplo, RTX 3070 Laptop): en `.env` pon `MODELO_LLM=qwen2.5:7b` y levanta con
`docker compose -f docker-compose.yml -f docker-compose.gpu.yml up -d`.

**Descarga los modelos** (una sola vez; quedan en el volumen de Ollama):

```powershell
docker compose exec ollama ollama pull qwen2.5:3b        # o qwen2.5:7b con GPU
docker compose exec ollama ollama pull bge-m3
docker compose exec ollama ollama pull nomic-embed-text  # opcional: línea base de la guía
```

| Herramienta | Dirección |
|---|---|
| Swagger de la API | http://localhost:8000/docs |
| MLflow | http://localhost:5000 |
| Prometheus | http://localhost:9090 |
| Grafana | http://localhost:3000 (admin / admin) → carpeta **LLMOps** |
| Ollama (solo para pruebas desde Windows) | http://localhost:11435 |

**Si un puerto está ocupado** (`ports are not available`): Ollama de Docker usa el 11435 para no chocar con un Ollama instalado en Windows. MLflow usa el 5000, igual que el laboratorio de Airflow: apaga uno de los dos (`docker compose down` en su carpeta) o cambia `MLFLOW_PUERTO` en `.env`.

## Uso

1. **Verifica** `GET /health`: Ollama debe aparecer `ok` y `faltan_modelos` debe estar vacío.
2. **Indexa** con `POST /indexar`. Salen 36 artículos, 421 páginas y unos 2.000 fragmentos. Con `bge-m3` tarda unos minutos con GPU y más en CPU.
3. **Pregunta** con `POST /preguntar`:
   ```json
   {"pregunta": "¿Qué técnicas usa SORT para predecir el movimiento y asociar las detecciones?", "top_k": 4, "prompt": "v2"}
   ```
   La respuesta trae las citas, las citas inválidas, si hubo abstención, los tokens, la velocidad, los tiempos y los fragmentos fuente con su similitud.
4. **Trazas:** MLflow → modo **GenAI** → experimento `rag_bibliografia_trazas` → **Traces**. Cada consulta muestra `pipeline_rag` → `recuperar_fragmentos` + `generar_respuesta_llm`, con etiquetas `prompt_version`, `prompt_huella`, `modelo_llm` y `top_k`.
5. **Dashboard:** Grafana → *Dashboards* → **LLMOps** → *Monitoreo LLMOps: RAG bibliografía*.
6. **Evaluación sistemática:**
   ```powershell
   docker compose exec api python /proyecto/evaluacion/evaluar.py                      # 4 configuraciones × 18 preguntas
   docker compose exec api python /proyecto/evaluacion/evaluar.py --solo citas_v2_k4    # solo una
   docker compose exec api python /proyecto/evaluacion/evaluar.py --limite 5            # prueba rápida
   ```
   Luego, en MLflow → modo **Model training** → experimento `evaluacion_rag_bibliografia` → selecciona los runs → **Compare**. Cada run trae como artefacto el CSV con todas las respuestas.

## Experimentos (Parte XI de la guía)

| Experimento | Cómo | Qué mirar |
|---|---|---|
| A. Tamaño del contexto | Runs `citas_v2_k1`, `k4`, `k8` | hit@k contra `tokens_entrada_medio` y latencia |
| B. Versión del prompt | `base_v1_k4` contra `citas_v2_k4` | `cita_correcta`, `respuestas_sin_cita`, `abstencion_correcta` |
| C. Preguntas sin evidencia | Preguntas 16 a 18 del CSV | `abstencion_correcta`: ¿se abstiene o inventa? |
| D. Modelo de embeddings | `MODELO_EMBEDDING=nomic-embed-text` en `.env` → `docker compose up -d api` → `/indexar` → `evaluar.py --solo citas_v2_k4` | hit@k de `nomic` (solo inglés) contra `bge-m3` (multilingüe) |
| F. Encabezado contextual | `ENCABEZADO_EN_EMBEDDING=false` (línea base) contra `true` → reindexar → `evaluar.py` | hit@k y MRR. Sin encabezado, la pregunta sobre SORT recuperaba artículos que *citan* SORT y no el artículo original |
| E. Temperatura | Cambia `temperatura` en `evaluacion/configuraciones.yaml` | Variabilidad entre repeticiones |

## Resultados

Ronda de evaluación con `qwen2.5:7b` + `bge-m3` (RTX 3070 Laptop) y encabezado contextual activado:

| Configuración | hit@k | MRR | Cita correcta | Cobertura | Abstención correcta | Tokens entrada | Latencia media |
|---|---|---|---|---|---|---|---|
| base_v1_k4 | 1,00 | 0,97 | 0,00 | 0,88 | 1,00 | 1.341 | 3,9 s |
| citas_v2_k4 | 1,00 | 0,97 | 1,00 | 0,83 | 1,00 | 1.481 | 2,3 s |
| citas_v2_k1 | 0,93 | 0,93 | 0,67 | 0,51 | 1,00 | 569 | 1,6 s |
| citas_v2_k8 | 1,00 | 0,97 | 1,00 | 0,87 | 1,00 | 2.728 | 7,0 s |

Sin el encabezado contextual (primera ronda), hit@4 era 14/15: la pregunta sobre SORT recuperaba artículos que lo citan y no el original. Interpretación en `docs/pitch.md`.

## Entregables de la guía (Paso 32)

| # | Evidencia | Dónde |
|---|---|---|
| 1 | Arquitectura de 5 servicios | `docker-compose.yml` y el diagrama de arriba |
| 2 | Ollama ejecutando el modelo local | `docker compose exec ollama ollama run qwen2.5:3b "Explica qué es LLMOps"` |
| 3 | Documentos e indexación | `POST /indexar` y `GET /catalogo` |
| 4 | Consulta y fragmentos recuperados | `POST /preguntar` → `fuentes` |
| 5 | Traza completa en MLflow | Experimento `rag_bibliografia_trazas` |
| 6 | PromQL de tokens, latencia y similitud | Paneles del dashboard (cada uno muestra su consulta) |
| 7 | Dashboard de Grafana | Aprovisionado automáticamente |
| 8 | Comparación de 3 valores de `top_k` | Runs `k1` / `k4` / `k8` |
| 9 | Temperatura, preguntas sin evidencia y calidad | Experimentos C y E y métricas de evaluación |
| 10 | Conclusiones | `docs/pitch.md`, con los números de tus corridas |

## Estructura

```
app/            API: main.py, rag.py, prompts.py, metricas.py, config.py
corpus/         catalogo.csv (id, referencia, título, incluir). Los PDF NO se versionan
prompts/        asistente_v1.yaml, asistente_v2.yaml
evaluacion/     preguntas.csv, configuraciones.yaml, evaluar.py
grafana/        datasource + dashboard aprovisionados
mlflow/ prometheus/
datos/          índices por modelo de embeddings y resultados (fuera de git)
tests/          pytest con Ollama simulado (21 pruebas)
docs/pitch.md   guion del pitch
```

## Validación

- `pytest`: 21 pruebas con Ollama simulado (fragmentación, catálogo, prompts, citas, API, métricas, evaluación) y lectura de los 36 PDF reales.
- Prueba de extremo a extremo: API real más un Ollama simulado por HTTP, indexación de los 36 PDF (1.983 fragmentos, 19 s de lectura) y las 4 configuraciones de evaluación registradas en MLflow. Esta prueba encontró y corrigió dos errores del script de evaluación.
- No se pudo probar aquí: la calidad real de `bge-m3` y `qwen2.5`, que requiere descargar los modelos en tu equipo.

**Nota de derechos de autor:** los PDF se montan en solo lectura desde tu disco y nunca se suben al repositorio. MLflow guarda fragmentos de texto en las trazas y en los artefactos, así que no publiques ese servidor.
