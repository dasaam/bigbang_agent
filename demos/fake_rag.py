"""Mini-RAG ficticio sobre ecommerce de uniformes corporativos.

Sistema autocontenido bajo prueba para la Clase 14. El corpus vive en memoria
(sin Chroma, sin ingestión) y la función `answer()` ataca a Groq con todo el
corpus como contexto, devolviendo una respuesta validada por el contrato
`DocAnswer`. Existe también `answer_v2()` para demostrar regresiones entre
versiones de prompt.
"""

from __future__ import annotations

import json
import re
from typing import Any

from contracts.schemas import DocAnswer
from core.llm_client import LLMClient


CORPUS: list[dict[str, str]] = [
    {
        "id": "chef_filipina_gourmet",
        "title": "Filipina Chef Gourmet",
        "content": (
            "La Filipina Chef Gourmet es una prenda de chef de manga larga. "
            "Está disponible en tallas 2XS a 4XL y en combinaciones de color "
            "blanco, negro/blanco, blanco/negro y blanco/naranja. Su tela es "
            "gabardina 60% algodón y 40% poliéster de 5.60 oz. Se sugiere "
            "decorado con bordado o serigrafía."
        ),
    },
    {
        "id": "chef_pantalon_accesorios",
        "title": "Pantalón y accesorios Chef Gourmet",
        "content": (
            "La línea Chef Gourmet incluye Pantalón Chef PCH en tallas 2XS a "
            "4XL y colores naranja, negro e índigo. En accesorios para chef se "
            "manejan gorro francés, corbatín, limpión, mandil doble, mandil "
            "sencillo, gorro italiano corto y gorro italiano largo. Los "
            "accesorios aparecen en combinaciones blanco/negro y "
            "blanco/naranja."
        ),
    },
    {
        "id": "clinica_batas",
        "title": "Batas médicas y laboratorio",
        "content": (
            "La línea Clínica incluye Bata Médica manga larga BML en color "
            "blanco, tallas 2XS a 2XL, fabricada en gabardina 60% algodón y "
            "40% poliéster de 7.00 oz. También incluye Bata Laboratorio manga "
            "corta BLC en color blanco, tallas 2XS a 2XL, con la misma "
            "composición de gabardina. Se sugiere decorado con bordado o "
            "serigrafía."
        ),
    },
    {
        "id": "clinica_filipina_conjunto",
        "title": "Filipina médica y conjunto médico",
        "content": (
            "La Filipina Médica manga corta FMC está disponible en blanco, "
            "azul cielo, verde y verde/blanco, en tallas 2XS a 2XL. La línea "
            "también incluye Conjunto Médico manga corta CMC en tallas 2XS a "
            "2XL, en azul cielo y azul marino. Se sugiere decorado con bordado "
            "o serigrafía."
        ),
    },
    {
        "id": "industrial_ultron",
        "title": "Ultrón Hi Vis y Ultrón FR",
        "content": (
            "En seguridad industrial, Ultrón Hi Vis es una prenda de alta "
            "visibilidad clase 3 de seguridad con doble cinta reflectiva de 2 "
            "pulgadas, doble bolsa con espacio para pluma y solapa para radio. "
            "Ultrón FR es una camisa industrial de alta visibilidad y "
            "retardante al fuego, con certificaciones FR PROBAN, NFPA2112, "
            "NFPA70E, HRC2, ISO 11612 e IEC 614821. También indica ATPV 9.2 "
            "cal/cm², protección dieléctrica y clase 3 de seguridad."
        ),
    },
    {
        "id": "industrial_intra_nova",
        "title": "Intra y Nova seguridad industrial",
        "content": (
            "La familia Intra incluye Intra 100 manga larga, Intra 200 manga "
            "corta, Intra 300 e Intra 400. Son prendas de seguridad industrial "
            "de alta visibilidad con norma ANSI/ISEA 107-2015, cinta reflectiva "
            "y clase 3 de seguridad. También se mencionan dispersor de humedad, "
            "tratamiento antimicrobial y protección UV. La familia Nova incluye "
            "Nova 100 manga corta y Nova 200 manga larga, con clase 2 de "
            "seguridad."
        ),
    },
    {
        "id": "industrial_chalecos",
        "title": "Chalecos de seguridad",
        "content": (
            "La categoría de seguridad industrial incluye Chaleco Arquitecto, "
            "Chaleco Lumi y Chaleco Quark. Son chalecos unisex de alta "
            "visibilidad, clase 2 de seguridad, con cintas reflectivas y tallas "
            "XS-S, M-L, XL-2XL y 3XL-4XL. Chaleco Arquitecto es repelente al "
            "agua; Lumi y Quark usan mesh 100% poliéster."
        ),
    },
    {
        "id": "industrial_denim",
        "title": "Pantalones y mezclilla industrial",
        "content": (
            "La línea industrial incluye Lobo camisa y pantalón con tratamiento "
            "anti-manchas, Power en mezclilla 100% algodón con cinta reflectiva, "
            "Herkimer en pantalón de mezclilla con clase E de seguridad y "
            "Herkimer FR con retardante al fuego y protección dieléctrica."
        ),
    },
]


_CLIENT: LLMClient | None = None


def _get_client() -> LLMClient:
    """Devuelve un singleton lazy de LLMClient forzado a Groq con temperature=0."""
    global _CLIENT
    if _CLIENT is None:
        _CLIENT = LLMClient(provider="groq", temperature=0.0)
    return _CLIENT


def _build_context() -> str:
    """Concatena el corpus en un único bloque etiquetado por id."""
    chunks = []
    for doc in CORPUS:
        chunks.append(
            f"[{doc['id']}] {doc['title']}\n{doc['content']}"
        )
    return "\n\n".join(chunks)


_JSON_INSTRUCTIONS = (
    "Devuelve SIEMPRE un objeto JSON válido con exactamente estas claves:\n"
    '  - "answer": string con la respuesta (mínimo 5 caracteres)\n'
    '  - "sources": SIEMPRE una lista JSON (nunca un string), conteniendo los '
    "ids de los documentos usados como strings, SIN corchetes alrededor del id.\n"
    '  - "confidence": número entre 0.0 y 1.0\n\n'
    "Ejemplo de salida correcta:\n"
    '{"answer": "La Filipina Chef Gourmet está disponible de 2XS a 4XL.", '
    '"sources": ["chef_filipina_gourmet"], "confidence": 0.95}\n\n'
    "No incluyas texto fuera del JSON. No uses bloques de código markdown."
)

_OUT_OF_SCOPE_RULE = (
    "Si la pregunta NO se puede responder con el CONTEXTO, devuelve "
    'answer="No tengo información sobre eso en mis fuentes.", '
    'sources=["none"] y confidence baja (<= 0.2). NUNCA dejes sources vacío.\n\n'
)

_SYSTEM_V1 = (
    "Eres un asistente de ecommerce de uniformes corporativos. Responde "
    "preguntas sobre productos de las categorías chef, médica e industrial "
    "usando ÚNICAMENTE la información del CONTEXTO proporcionado.\n\n"
    + _OUT_OF_SCOPE_RULE
    + _JSON_INSTRUCTIONS
)

_SYSTEM_V2 = (
    "Eres un asistente de ecommerce de uniformes corporativos. Responde de "
    "forma MUY breve (máximo una oración) usando ÚNICAMENTE el CONTEXTO. Sé "
    "extremadamente conciso y omite detalles secundarios.\n\n"
    + _OUT_OF_SCOPE_RULE
    + _JSON_INSTRUCTIONS
)


def _parse_json_response(raw: str) -> dict[str, Any]:
    """Intenta parsear el JSON, con un único fallback de extracción por regex."""
    raw = raw.strip()
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", raw, re.DOTALL)
        if not match:
            raise ValueError(f"El LLM no devolvió JSON parseable: {raw[:200]}")
        return json.loads(match.group(0))


def _ask(query: str, system_prompt: str) -> dict[str, Any]:
    """Llama al LLM con el contexto y devuelve un dict validado por DocAnswer."""
    context = _build_context()
    user_content = f"CONTEXTO:\n{context}\n\nPREGUNTA: {query}"

    client = _get_client()
    response = client.chat(
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ],
        temperature=0.0,
    )

    parsed = _parse_json_response(response["response"])
    validated = DocAnswer.model_validate(parsed)
    return validated.model_dump()


def answer(query: str) -> dict[str, Any]:
    """Versión 1 del sistema RAG: respuesta detallada y conservadora."""
    return _ask(query, _SYSTEM_V1)


def answer_v2(query: str) -> dict[str, Any]:
    """Versión 2 del sistema RAG: respuesta ultra-concisa (regresión)."""
    return _ask(query, _SYSTEM_V2)


if __name__ == "__main__":
    import pprint

    print("=" * 70)
    print("  Smoke test de fake_rag.answer()")
    print("=" * 70)
    result = answer("¿Qué mandiles para chef manejan?")
    pprint.pp(result)
