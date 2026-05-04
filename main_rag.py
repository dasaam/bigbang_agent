import os
import shutil
import time

from dotenv import load_dotenv
from openai import OpenAI

from rag.ingestion import load_directory, chunk_by_paragraphs, chunk_pdf_by_page
from rag.vectorstore import create_vectorstore, index_chunks, search as vector_search
from rag.retrieval import (
    BM25Index,
    HybridRetriever,
    generate_multi_queries,
    multi_query_search,
    rerank,
    compress_context,
    compress_with_reranker,
    advanced_rag_query,
    call_llm,
)

load_dotenv()

# --- Colores ANSI ---
BOLD = "\033[1m"
RESET = "\033[0m"
CYAN = "\033[96m"
GREEN = "\033[92m"
YELLOW = "\033[93m"
MAGENTA = "\033[95m"
RED = "\033[91m"
DIM = "\033[2m"
BLUE = "\033[94m"
WHITE = "\033[97m"

# --- Configuración del LLM (Groq) ---
client = OpenAI(
    base_url="https://api.groq.com/openai/v1",
    api_key=os.environ.get("GROQ_API_KEY"),
)
MODEL = "openai/gpt-oss-120b"

# =========================================================================
# Helpers de presentación
# =========================================================================

def header(paso: str, titulo: str, color: str = CYAN) -> None:
    print(f"\n{color}{BOLD}{'=' * 80}")
    print(f"  {paso}: {titulo}")
    print(f"{'=' * 80}{RESET}")

def subheader(texto: str, color: str = YELLOW) -> None:
    print(f"\n  {color}{BOLD}{texto}{RESET}")

def info(texto: str) -> None:
    print(f"  {DIM}{texto}{RESET}")

def pause(msg: str = "Presiona Enter para continuar...") -> None:
    """Pausa la ejecución hasta que el usuario presione Enter."""
    input(f"\n{DIM}>>> {msg}{RESET}")

def result_line(idx: int, score: float, source: str, preview: str,
                color: str = YELLOW) -> None:
    print(f"  {color}{idx}. [{score:.4f}] [{source}]{RESET}")
    print(f"     {DIM}{preview}{RESET}")

def rag_generate(context: str, question: str) -> str:
    """Genera respuesta con el LLM usando contexto y pregunta."""
    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {
                "role": "system",
                "content": (
                    "Responde basándote ÚNICAMENTE en el contexto proporcionado. "
                    "Si no encuentras la respuesta, di 'No tengo información suficiente'. "
                    "Responde en español."
                ),
            },
            {
                "role": "user",
                "content": f"CONTEXTO:\n{context}\n\nPREGUNTA: {question}",
            },
        ],
        temperature=0.2,
    )
    return response.choices[0].message.content

def print_chunks(results, color=YELLOW, max_preview=150) -> None:
    for i, r in enumerate(results, 1):
        source = os.path.basename(r.metadata.get("source", "?"))
        preview = r.content[:max_preview].replace("\n", " ")
        if len(r.content) > max_preview:
            preview += "..."
        result_line(i, r.score, source, preview, color)


def main() -> None:
    # Limpiar base de datos anterior para empezar limpio
    if os.path.exists("./chroma_db"):
        shutil.rmtree("./chroma_db")

    # Paso 1: Cargar documentos
    print(f"\n{CYAN}{BOLD}{'=' * 80}")
    print(f"PASO 1: Carga de documentos")
    print(f"{'=' * 80}{RESET}")
    documents = load_directory("./data/")
    print(f"\nDocumentos cargados: {BOLD}{len(documents)}{RESET}")
    for doc in documents:
        print(f"  - {doc.metadata['source']} ({len(doc.content)} caracteres)")

    pause("Enter para hacer chunking...")

    # Paso 2: Chunking
    print(f"\n{MAGENTA}{BOLD}{'=' * 80}")
    print("PASO 2: Chunking (PDF por página, otros por párrafos)")
    print(f"{'=' * 80}{RESET}")
    all_chunks = []
    for doc in documents:
        """
        if doc.metadata.get("type") == "pdf":
            chunks = chunk_pdf_by_page(doc.metadata["source"])
            strategy = "page_product"
        else:
            chunks = chunk_by_paragraphs(doc, max_chunk_size=800)
            strategy = "paragraphs"
        """    
        chunks = chunk_pdf_by_page(doc.metadata["source"])
        strategy = "page_product"

        all_chunks.extend(chunks)
        print(
            f"  {MAGENTA}{doc.metadata['source']}: {BOLD}{len(chunks)} chunks "
            f"[{strategy}]{RESET}"
        )

    print(f"\n  Total de documentos: {len(documents)}")
    print(f"  Total de chunks: {MAGENTA}{BOLD}{len(all_chunks)}{RESET}")

    pause("Enter para indexar en ChromaDB...")

    # Paso 3: Indexar
    print(f"\n{CYAN}{BOLD}{'=' * 80}")
    print(f"PASO 3: Indexación en ChromaDB")
    print(f"{'=' * 80}{RESET}")
    collection = create_vectorstore("novatech_docs")
    indexed = index_chunks(collection, all_chunks)
    print(f"\n  Indexación completa: {CYAN}{BOLD}{indexed} chunks indexados{RESET}")

    pause("Enter para ejecutar queries RAG...")

    # Paso 4: Queries RAG
    queries = [
        "¿Que tipos mandiles para chef tienes?",
    ]


    for i, question in enumerate(queries, 1):
        print(f"\n{CYAN}{BOLD}{'=' * 80}")
        print(f"QUERY {i}/{len(queries)}: {question}")
        print(f"{'=' * 80}{RESET}")

        
        # =====================================================================
        # PASO 6: Hybrid Search — BM25 + Vector
        # =====================================================================
        header("PASO 6", "Hybrid Search — BM25 + Vector combinados", YELLOW)
        
        hybrid = HybridRetriever(collection, all_chunks, alpha=0.5)
        t0 = time.time()
        hybrid_results = hybrid.search(question, top_k=5)
        hybrid_time = time.time() - t0

        subheader(f"Chunks recuperados (Hybrid, alpha=0.5) — {hybrid_time:.2f}s:")
        print_chunks(hybrid_results, YELLOW)

        context = "\n\n---\n\n".join(r.content for r in hybrid_results)
        answer_hybrid = rag_generate(context, question)
        print(f"\n  {GREEN}{BOLD}Respuesta Hybrid Search:{RESET}\n  {GREEN}{answer_hybrid}{RESET}")
        
        
        """
        # =====================================================================
        # PASO 8: Re-Ranking — Cross-Encoder
        # =====================================================================
        # Búsqueda inicial (vector)
        subheader("A) Vector search inicial (top 10 candidatos):")
        candidates = vector_search(collection, question, n_results=10)
        print_chunks(candidates[:5])
        if len(candidates) > 5:
            info(f"    ... y {len(candidates) - 5} más")

        # Reranking
        subheader("B) Después de Re-Ranking con Cross-Encoder:")
        t0 = time.time()
        reranked = rerank(question, candidates, top_k=5)
        rr_time = time.time() - t0

        print_chunks(reranked, BLUE)
        print(f"    {DIM}Re-ranking: {rr_time:.2f}s{RESET}")

        context = "\n\n---\n\n".join(r.content for r in reranked)
        answer_rr = rag_generate(context, question)
        print(f"\n  {GREEN}{BOLD}Respuesta con Re-Ranking:{RESET}\n  {GREEN}{answer_rr}{RESET}")
        """
        



        if i < len(queries):
            pause("Enter para la siguiente query...")

    

    pause("Enter para la prueba anti-alucinación...")


if __name__ == "__main__":
    main()
