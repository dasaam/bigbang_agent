# Bigbang RAG

Bigbang RAG es un proyecto Python para construir un bot que permita a los clientes del ecommerce explorar el catalogo de productos en PDF para la empresa donde trabajo en español. Combina un pipeline RAG clásico con ChromaDB, embeddings locales, búsqueda híbrida BM25 + vectorial, agentes con herramientas, un agente ReAct y un grafo multiagente con verificación de calidad y Human-in-the-Loop.

El caso de uso principal es responder preguntas sobre documentos ubicados en `data/`, por ejemplo catálogos de prendas para chef, médicos y seguridad.

## Características

- Ingesta de documentos `.pdf` se eligio este formato ya que el catalogo actualmente esta en pdf y yo lo corte en 3 secciones  que son categorias de chef, medicos y de seguridad.
- Chunking por página para PDFs con la herramienta pypdf, se eligio esta tecnica ya que se probo hacerlo por parrafos pero el rag no mostraba respuestas eficientes y esto porque el PDF del catalgo en la mayoria de paginas un producto es una pagina entonces para este proyecto se tomo la desicion de hacer el chinking por pagina.
- Embeddings locales con `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` de Hugging Face este es un modelo multilenguaje.
- Vector store persistente con ChromaDB, una base de datos vectorial local para guardar los chunks convertidos en vectores.
- Retrieval híbrido: BM25 + similitud vectorial, para el proyecto se determino que es suficiente usar una busqueda hibrida con el algoritmo BM25, esto porque al hacer pruebas el top-k de los chunks recuperados no era suficiente para responder ciertas preguntas entonces al implementar la busqueda hibrida mejoro bastante ya que podemos buscar por terminos especifcos y a parte por similitud semantica gracias a la similitud de coseno. Por lo tanto no se implementaron las demas tecnicas multiquery, rekank y compresion para ahorrar tokens.
- Generación de respuestas con LLM vía Groq/OpenAI-compatible API.
- Cliente LLM configurable para Gemini o Groq.
- Agente ReAct con herramientas `search_docs`, `lookup` y `Finish`, cabe resltar que este agente react hace la misma busqueda hibrida ya que la intencion es que nos responda correctametne el flujo es Pregunta -> Pensamiento -> Accion -> Observacion -> Final entonces el agente tiene la autonomina de formar su cadena de pensamiento y cuando crea que tiene la respuesta entonces llamar la herramienta de finalizar.
- Grafo multiagente con LangGraph: planner, retriever, executor, verifier y gate humano, el retriver es una importacion de nuestro react_agent para que pueda consultar nuestro rag y la busqueda hibrida cuando el score es menor a 0.8 o hay 3 iteracion o hay palabras de riesgo se activa HITL.
- Evaluaciones offline con golden answers, similitud semántica y keywords requeridas.

## Arquitectura

```text
.
├── agents/                 # Agentes, herramientas y orquestación
│   ├── bigbang_agent.py     # Agente secuencial Bigbang RAG
│   ├── bigbang_react_agent.py
│   ├── multi_agent_graph.py # LangGraph multiagente + HITL
│   ├── hitl.py              # Human-in-the-Loop y evaluación de riesgo
│   ├── tools.py             # Tools reales sobre ChromaDB
│   └── orchestration/       # Pipeline y ToolRegistry
├── contracts/               # Esquemas Pydantic de salida
├── core/                    # Configuración, logging y cliente LLM
├── data/                    # PDFs fuente
├── demos/                   # Mini-RAG de ejemplo para evaluación
├── evals/                   # Dataset, golden tests y runner
├── memory/                  # Checkpointing para LangGraph
├── rag/                     # Ingesta, embeddings, vectorstore y retrieval
├── app.py                   # Interfaz principal con Streamlit
├── main_rag.py              # Demo interactiva del pipeline RAG
├── requirements.txt
└── Makefile
```

### Flujo RAG

```mermaid
flowchart LR
    A[Documentos en data/] --> B[Ingesta]
    B --> C[Chunking por pagina/parrafo]
    C --> D[Embeddings locales]
    D --> E[ChromaDB]
    E --> F[Busqueda vectorial]
    C --> G[BM25]
    F --> H[HybridRetriever]
    G --> H
    H --> I[Contexto recuperado]
    I --> J[LLM]
    J --> K[Respuesta en espanol]
```

### Flujo Multiagente

```mermaid
flowchart TD
    START([Inicio]) --> P[Planner]
    P --> R[Retriever ReAct]
    R --> E[Executor]
    E --> V[Verifier]
    V -->|score bajo| E
    V -->|score aceptable o max intentos| H[Human Gate]
    H -->|auto-aprobado| END([Fin])
    H -->|riesgo alto / force_review| U[Revision humana]
    U --> END
```

## Requisitos

- Python 3.10 o superior.
- Una clave de Groq para ejecutar los scripts principales basados en `GROQ_API_KEY`.
- Opcionalmente una clave de Gemini si se usa `core.llm_client.LLMClient` con `LLM_PROVIDER=gemini`.
- Espacio en disco para modelos de `sentence-transformers`. La primera ejecución descarga modelos locales.

> Nota: `agents/multi_agent_graph.py` usa `langchain-openai`, `langchain-core` y `langgraph`. Si vas a usar el grafo multiagente, instala esas dependencias además de `requirements.txt`.

## Setup

1. Crear y activar un entorno virtual:

```bash
python -m venv .venv
source .venv/bin/activate
```

2. Instalar dependencias base:

```bash
pip install -r requirements.txt
```

3. Crear archivo `.env` en la raíz del proyecto:

```bash
GROQ_API_KEY=tu_clave_de_groq
GROQ_MODEL=openai/gpt-oss-120b
GROQ_FALLBACK_MODEL=llama-3.3-70b-versatile
GROQ_BASE_URL=https://api.groq.com/openai/v1

# Opcional si usas core.llm_client con Gemini
LLM_PROVIDER=groq
LLM_MODEL=llama-3.3-70b-versatile
LLM_TEMPERATURE=0.2
GEMINI_API_KEY=
GEMINI_MODEL=gemini-3-flash-preview

# Opcional para metricas de costo
INPUT_COST_PER_1M_TOKENS=0.0
OUTPUT_COST_PER_1M_TOKENS=0.0

# Checkpointing del grafo: development, staging o production
DOCOPS_ENV=development
SQLITE_DB_PATH=docops_checkpoints.db
DATABASE_URL=
```

4. Verificar que existan documentos en `data/`:

```text
data/CatSEP2025_chef.pdf
data/CatSEP2025_medic.pdf
data/CatSEP2025_seguridad.pdf
```

## Uso

### Interfaz principal con Streamlit

La forma principal de usar Bigbang RAG es desde la interfaz web de Streamlit:

```bash
.venv/bin/streamlit run app.py
```

Si tienes el entorno virtual activado, también puedes usar:

```bash
streamlit run app.py
```

La interfaz permite:

- Hacer N preguntas desde la caja de chat, sin queries hardcodeadas.
- Mantener una conversación por sesión mediante un `thread_id`.
- Ver la respuesta final del agente como mensaje del bot.
- Revisar la traza completa del grafo en expanders: Planner, Retriever, Executor, Verifier y Human Gate si aparece.
- Resolver pausas HITL desde la pestaña **Revisión humana**, separada del chat del cliente.
- Iniciar una conversación limpia con el botón **Nueva conversación**.

El botón **Nueva conversación** genera un nuevo `thread_id`, borra el historial visible del chat y limpia cualquier estado pendiente de HITL en la sesión de Streamlit. No borra documentos, no reinicia ChromaDB y no modifica el índice.

Si el grafo cae naturalmente en una pausa por revisión humana, el chat del cliente muestra:

```text
Aguarde un momento, se está consultando con un humano.
```

La decisión se toma desde la pestaña **Revisión humana**. Ahí se muestra el `thread_id`, riesgo, quality score, draft generado y tres acciones de demo:

- **Aprobar**: reanuda el grafo con `{"approved": true}`.
- **Editar y aprobar**: reanuda el grafo con `{"approved": true, "edited_draft": "..."}`.
- **Rechazar**: reanuda el grafo con `{"approved": false, "reason": "..."}`.

La reanudación usa `resume_docops(thread_id, decision)`, por lo que continúa desde el checkpoint de LangGraph donde quedó pausado. La interfaz nunca fuerza HITL: llama al agente con `force_review=False`.

### Ejecutar grafo multiagente por consola

El ejemplo original por consola sigue disponible:

```bash
python -m agents.multi_agent_graph
```

Este modo conserva el comportamiento de demo definido en `agents/multi_agent_graph.py`, incluyendo los ejemplos hardcodeados del bloque `__main__` y el fallback del `executor_agent`.

### Ejecutar demo PIPELINE RAG interactiva

```bash
python main_rag.py
```

Este script técnico:

1. Elimina `./chroma_db` para comenzar desde cero.
2. Carga los documentos de `./data/`.
3. Genera chunks por página.
4. Indexa los chunks en ChromaDB.
5. Ejecuta una consulta de ejemplo con búsqueda híbrida.
6. Genera una respuesta con el LLM usando solo el contexto recuperado.

El script contiene pausas con `Enter` para mostrar cada etapa paso a paso.


Herramientas disponibles:

- `search_docs["query"]`: busca en los documentos indexados.
- `lookup["term"]`: busca un término dentro del último contexto recuperado.
- `Finish["respuesta"]`: termina la ejecución.

## Evaluaciones

Ejecutar el dataset curado de ecommerce de uniformes contra el demo `demos.fake_rag`:

```bash
make eval
```

Equivalente a:

```bash
python -m evals.runner
```

El reporte se guarda en:

```text
evals/results/results.json
```

La evaluación usa:

- Similitud coseno con `sentence-transformers`.
- Keywords obligatorias por caso.
- Agregados por categoría: `chef`, `medica`, `industrial`, `out_of_scope`.

El fake RAG de evaluación usa un corpus en memoria con productos de uniformes corporativos: accesorios y prendas chef, batas y conjuntos médicos, y prendas de seguridad industrial.

Limpiar resultados:

```bash
make clean-results
```

## Componentes principales

### `rag/ingestion.py`

Define los modelos `Document` y `Chunk`. Carga archivos soportados y aplica estrategias de chunking:

- PDFs: `chunk_pdf_by_page`.

### `rag/embeddings.py`

Genera embeddings locales con:

```text
sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2
```

### `rag/vectorstore.py`

Crea una colección ChromaDB persistente en `./chroma_db`, indexa chunks y ejecuta búsqueda vectorial con métrica coseno.

### `rag/retrieval.py`

Implementa técnicas avanzadas de recuperación:

- BM25.
- Hybrid search.
- Pipeline avanzado RAG.

### `agents/`

Contiene tres niveles de agente:

- `ReactAgent`: ciclo Thought/Action/Observation con tools. Usa `agents.tools` para consultar ChromaDB. Si la colección `bigbang_docs` no existe, el tool la crea automáticamente, carga los PDFs desde `data/`, aplica chunking por página e indexa los chunks en `chroma_db/`.
- `multi_agent_graph`: sistema LangGraph con planner, retriever, executor, verifier y gate humano.

### `core/`

Centraliza configuración, logging y cliente LLM. `LLMClient` soporta Gemini y Groq, registra métricas de tokens, latencia y costo estimado.

### `memory/`

Configura checkpointing para LangGraph:

- `development`: memoria RAM.
- `staging`: SQLite.
- `production`: PostgreSQL, si está instalado el paquete correspondiente.

## Datos y persistencia

- Los documentos fuente viven en `data/`.
- ChromaDB persiste en `chroma_db/`.
- `main_rag.py` elimina `chroma_db/` al iniciar para reconstruir el índice.
- `agents.tools` crea o reutiliza la colección automáticamente si no existe.

## Problemas comunes

### Falta `GROQ_API_KEY`

Configura `.env` o exporta la variable:

```bash
export GROQ_API_KEY="tu_clave"
```

### Primera ejecución lenta

Es normal. `sentence-transformers` descarga modelos locales la primera vez.


### Respuestas sin contexto

Verifica que:

- `data/` tenga documentos soportados.
- `chroma_db/` esté indexado.
- La colección usada sea `bigbang_docs`.
- La pregunta tenga relación con los documentos.

## Estado del proyecto

Bigbang RAG funciona como laboratorio de AI Engineering para RAG, agentes, orquestación, HITL y evaluación. La implementación está orientada a aprendizaje y demostración, por lo que algunas rutas son demos interactivas y otras están listas para reutilizarse desde código.
