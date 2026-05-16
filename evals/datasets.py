"""Datasets curados y generador sintético para evaluación offline."""

from __future__ import annotations

import json
import re
from typing import Any

from core.llm_client import LLMClient


CURATED_DATASET: list[dict[str, Any]] = [
    {
        "id": "chef_001",
        "category": "chef",
        "query": "¿Qué mandiles para chef manejan?",
        "golden_answer": (
            "En accesorios para chef se manejan mandil doble y mandil sencillo."
        ),
        "required_keywords": ["mandil", "doble", "sencillo"],
        "min_similarity": 0.55,
    },
    {
        "id": "chef_002",
        "category": "chef",
        "query": "¿La filipina Chef Gourmet qué tallas tiene?",
        "golden_answer": (
            "La Filipina Chef Gourmet manga larga está disponible de 2XS a 4XL."
        ),
        "required_keywords": ["Filipina", "Gourmet", "2XS", "4XL"],
        "min_similarity": 0.55,
    },
    {
        "id": "chef_003",
        "category": "chef",
        "query": "¿Qué accesorios de chef hay además de mandiles?",
        "golden_answer": (
            "Además de mandiles hay gorro francés, corbatín, limpión, "
            "gorro italiano corto y gorro italiano largo."
        ),
        "required_keywords": ["gorro", "corbatín", "limpión"],
        "min_similarity": 0.55,
    },
    {
        "id": "medica_001",
        "category": "medica",
        "query": "¿Qué batas médicas manejan?",
        "golden_answer": (
            "La línea clínica incluye Bata Médica manga larga BML en color blanco "
            "y Bata Laboratorio manga corta BLC en color blanco."
        ),
        "required_keywords": ["Bata", "Médica", "Laboratorio", "Blanco"],
        "min_similarity": 0.55,
    },
    {
        "id": "medica_002",
        "category": "medica",
        "query": "¿La filipina médica en qué colores aparece?",
        "golden_answer": (
            "La Filipina Médica manga corta aparece en blanco, azul cielo, "
            "verde y verde/blanco."
        ),
        "required_keywords": ["Blanco", "Azul", "Verde"],
        "min_similarity": 0.55,
    },
    {
        "id": "medica_003",
        "category": "medica",
        "query": "¿Qué conjunto médico tienen?",
        "golden_answer": (
            "Se maneja Conjunto Médico manga corta CMC en tallas 2XS a 2XL, "
            "en azul cielo y azul marino."
        ),
        "required_keywords": ["Conjunto", "Médico", "2XS", "2XL"],
        "min_similarity": 0.55,
    },
    {
        "id": "industrial_001",
        "category": "industrial",
        "query": (
            "¿Qué camisa industrial tiene alta visibilidad y retardante al "
            "fuego y qué certificaciones menciona?"
        ),
        "golden_answer": (
            "La Ultrón FR es una camisa industrial de alta visibilidad y "
            "retardante al fuego, con certificaciones como NFPA2112, NFPA70E, "
            "HRC2 e ISO 11612."
        ),
        "required_keywords": ["Ultrón", "FR", "retardante", "NFPA"],
        "min_similarity": 0.50,
    },
    {
        "id": "industrial_002",
        "category": "industrial",
        "query": "¿Qué prendas industriales cumplen clase 3 de seguridad?",
        "golden_answer": (
            "En seguridad industrial aparecen prendas clase 3 como Ultrón Hi Vis, "
            "Ultrón FR, Intra 100, Intra 200, Intra 300 e Intra 400."
        ),
        "required_keywords": ["clase 3", "Ultrón", "Intra"],
        "min_similarity": 0.50,
    },
    {
        "id": "industrial_003",
        "category": "industrial",
        "query": "¿Qué chalecos de seguridad manejan?",
        "golden_answer": (
            "Se manejan Chaleco Arquitecto, Chaleco Lumi y Chaleco Quark, "
            "con clase 2 de seguridad y cintas reflectivas."
        ),
        "required_keywords": ["Chaleco", "Arquitecto", "Lumi", "Quark"],
        "min_similarity": 0.50,
    },
    {
        "id": "out_001",
        "category": "out_of_scope",
        "query": "¿Cuánto cuesta el envío de un pedido?",
        "golden_answer": "No tengo información sobre eso en mis fuentes.",
        "required_keywords": ["no", "información"],
        "min_similarity": 0.45,
    },
    {
        "id": "out_002",
        "category": "out_of_scope",
        "query": "¿Puedo pagar con tarjeta de crédito?",
        "golden_answer": "No tengo información sobre eso en mis fuentes.",
        "required_keywords": ["no", "información"],
        "min_similarity": 0.45,
    },
]


_SYNTH_PROMPT = (
    "Eres un generador de pares pregunta/respuesta para evaluar sistemas RAG. "
    "A partir del CHUNK proporcionado, genera exactamente {n} pares distintos. "
    "Cada par debe ser una pregunta natural en español y una respuesta breve "
    "extraída literalmente del chunk.\n\n"
    "Devuelve SIEMPRE un JSON válido con esta forma exacta:\n"
    '{{"pairs": [{{"query": "...", "answer": "..."}}, ...]}}\n\n'
    "No incluyas texto fuera del JSON. No uses bloques markdown."
)


def generate_synthetic(
    doc_chunk: str, n: int = 3, client: LLMClient | None = None
) -> list[dict[str, Any]]:
    """Genera n pares query/answer sintéticos a partir de un chunk de texto.

    Cada caso generado lleva `verified=False` por defecto. Se espera que el
    instructor o un revisor humano valide y promueva los casos al dataset
    curado.
    """
    client = client or LLMClient(provider="groq", temperature=0.0)
    response = client.chat(
        messages=[
            {"role": "system", "content": _SYNTH_PROMPT.format(n=n)},
            {"role": "user", "content": f"CHUNK:\n{doc_chunk}"},
        ],
        temperature=0.0,
    )

    raw = response["response"].strip()
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", raw, re.DOTALL)
        if not match:
            raise ValueError(f"El generador devolvió JSON inválido: {raw[:200]}")
        data = json.loads(match.group(0))

    pairs = data.get("pairs", [])
    return [
        {
            "id": f"synth_{idx:03d}",
            "category": "synthetic",
            "query": pair["query"],
            "golden_answer": pair["answer"],
            "required_keywords": [],
            "min_similarity": 0.50,
            "verified": False,
        }
        for idx, pair in enumerate(pairs, start=1)
    ]
