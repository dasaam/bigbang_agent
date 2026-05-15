"""
Herramientas compartidas para los agentes Bigbang RAG.
Búsqueda en documentos (ChromaDB), lookup y parsing de acciones.
"""

import logging
import re
from pathlib import Path

import chromadb
from pydantic import BaseModel

from rag.ingestion import Chunk, chunk_pdf_by_page, load_directory
from rag.retrieval import HybridRetriever
from rag.vectorstore import create_vectorstore, index_chunks, search as vector_search

logger = logging.getLogger(__name__)


# ── Modelos Pydantic ──────────────────────────────────────────


class ToolCall(BaseModel):
    tool: str
    argument: str


class ToolResult(BaseModel):
    output: str
    success: bool
    source: str | None = None


# ── Estado interno ────────────────────────────────────────────

_last_search_context: str = ""
_collection_cache: chromadb.Collection | None = None
_hybrid_retriever_cache: HybridRetriever | None = None

# ── ChromaDB setup ────────────────────────────────────────────

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CHROMA_DIR = str(PROJECT_ROOT / "chroma_db")
DATA_DIR = str(PROJECT_ROOT / "data")
COLLECTION_NAME = "novatech_docs"


def _get_collection() -> chromadb.Collection:
    """Obtiene o crea la colección de ChromaDB para los agentes."""
    global _collection_cache
    if _collection_cache is not None:
        return _collection_cache

    client = chromadb.PersistentClient(path=CHROMA_DIR)

    existing_names = [c.name for c in client.list_collections()]
    if COLLECTION_NAME in existing_names:
        _collection_cache = client.get_collection(COLLECTION_NAME)
        logger.info("Loaded existing collection '%s'", COLLECTION_NAME)
        return _collection_cache

    logger.info("Creating new ChromaDB collection '%s'", COLLECTION_NAME)
    collection = create_vectorstore(COLLECTION_NAME, CHROMA_DIR)

    documents = load_directory(DATA_DIR)
    all_chunks = []
    for doc in documents:
        chunks = chunk_pdf_by_page(doc.metadata["source"])
        all_chunks.extend(chunks)
        logger.info(
            "Chunked %s into %d chunks [page_product]",
            doc.metadata["source"],
            len(chunks),
        )

    if all_chunks:
        indexed = index_chunks(collection, all_chunks)
        logger.info(
            "Indexed %d chunks from %d documents",
            indexed,
            len(documents),
        )

    _collection_cache = collection
    return _collection_cache


def _get_hybrid_retriever() -> HybridRetriever | None:
    """Construye o reutiliza el retriever híbrido sobre los chunks indexados."""
    global _hybrid_retriever_cache
    if _hybrid_retriever_cache is not None:
        return _hybrid_retriever_cache

    collection = _get_collection()
    stored = collection.get(include=["documents", "metadatas"])
    all_chunks = [
        Chunk(
            content=document,
            metadata=metadata or {},
            chunk_id=chunk_id,
        )
        for chunk_id, document, metadata in zip(
            stored["ids"],
            stored["documents"],
            stored["metadatas"],
        )
        if document
    ]

    if not all_chunks:
        return None

    _hybrid_retriever_cache = HybridRetriever(collection, all_chunks, alpha=0.5)
    return _hybrid_retriever_cache


# ── Herramientas ──────────────────────────────────────────────


def search_docs(query: str) -> str:
    """Busca documentos relevantes en ChromaDB."""
    global _last_search_context

    try:
        collection = _get_collection()
        retriever = _get_hybrid_retriever()
        search_results = (
            retriever.search(query, top_k=3)
            if retriever is not None
            else vector_search(collection, query, n_results=3)
        )

        if not search_results:
            return (
                f"No se encontraron documentos relevantes para: '{query}'. "
                "Intenta reformular."
            )

        formatted = []
        context_parts = []
        for i, result in enumerate(search_results, 1):
            source = result.metadata.get("source", "desconocido")
            formatted.append(f"[{i}] ({source}): {result.content}")
            context_parts.append(result.content)

        _last_search_context = "\n".join(context_parts)
        return "\n".join(formatted)

    except Exception as e:
        logger.error("Error en search_docs: %s", e)
        return f"Error al buscar documentos: {e}"


def lookup(term: str) -> str:
    """Busca un término específico en el último resultado de search_docs."""
    if not _last_search_context:
        return "No hay contexto previo. Usa search_docs primero."

    sentences = re.split(r"[.!?\n]+", _last_search_context)
    matches = [s.strip() for s in sentences if term.lower() in s.lower() and s.strip()]

    if matches:
        return " | ".join(matches[:3])
    return f"Término '{term}' no encontrado en el último resultado de búsqueda."


# ── Registro de herramientas ──────────────────────────────────

TOOLS_REGISTRY = {
    "search_docs": {
        "description": (
            "Busca información en los documentos internos de la empresa. "
            "Argumento: query de búsqueda."
        ),
        "function": search_docs,
    },
    "lookup": {
        "description": (
            "Busca un término específico dentro del último documento recuperado. "
            "Argumento: término a buscar."
        ),
        "function": lookup,
    },
    "Finish": {
        "description": (
            "Termina la ejecución con la respuesta final. "
            "Argumento: respuesta completa."
        ),
        "function": None,
    },
}


# ── Parsing y ejecución ──────────────────────────────────────


def parse_action(text: str) -> ToolCall:
    """Parsea texto de acción a un ToolCall."""
    pattern = r'(\w+)\s*[\[\(]\s*["\']?(.*?)["\']?\s*[\]\)]'
    match = re.search(pattern, text, re.DOTALL)

    if match:
        return ToolCall(tool=match.group(1), argument=match.group(2))

    return ToolCall(tool="error", argument=f"No se pudo parsear la acción: {text}")


def execute_tool(action: ToolCall) -> ToolResult:
    """Ejecuta una herramienta y retorna el resultado."""
    if action.tool == "error":
        return ToolResult(output=action.argument, success=False, source="parser")

    if action.tool not in TOOLS_REGISTRY:
        available = list(TOOLS_REGISTRY.keys())
        return ToolResult(
            output=f"Herramienta '{action.tool}' no encontrada. Disponibles: {available}",
            success=False,
            source=action.tool,
        )

    func = TOOLS_REGISTRY[action.tool]["function"]

    if func is None:
        return ToolResult(output=action.argument, success=True, source=action.tool)

    try:
        result = func(action.argument)
        return ToolResult(output=result, success=True, source=action.tool)
    except Exception as e:
        logger.error("Error executing tool '%s': %s", action.tool, e)
        return ToolResult(
            output=f"Error ejecutando {action.tool}: {e}",
            success=False,
            source=action.tool,
        )
