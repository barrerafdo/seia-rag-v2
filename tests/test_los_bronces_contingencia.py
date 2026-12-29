"""
Batería de pruebas en vivo para los casos de contingencia de Mina Los Bronces
(Los Bronces Integrado — Anglo American Sur S.A.) sobre SEIARAGAgentV2.

Ejecución:
    python tests/test_los_bronces_contingencia.py
"""

import re
import sys
import time
from pathlib import Path
from typing import Dict, List

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.rag_agent_v2 import SEIARAGAgentV2

FORBIDDEN_JARGON = [
    re.compile(r"\bLanceDB\b", re.IGNORECASE),
    re.compile(r"\bRAG\b"),
    re.compile(r"\bchunks?\b", re.IGNORECASE),
    re.compile(r"\bDocumento\s+Dorado\b", re.IGNORECASE),
]

TEST_CASES: List[Dict] = [
    {
        "id": "LB-1",
        "title": "Drenaje ácido, metales pesados y cargos previos",
        "query": (
            "¿Qué antecedentes sobre drenaje ácido, aumento de metales pesados "
            "(cobre, hierro, manganeso, aluminio) y cargos sancionatorios previos "
            "registra el expediente de Los Bronces Integrado?"
        ),
        "compound_bi": False,
    },
    {
        "id": "LB-2",
        "title": "Tranques Pérez Caldera, Estero San Francisco y rebalses",
        "query": (
            "¿Qué riesgos y observaciones existen en Los Bronces Integrado sobre "
            "los tranques de relaves Pérez Caldera I y II en la cuenca del Estero "
            "San Francisco ante rebalses, deshielos o filtraciones?"
        ),
        "compound_bi": False,
    },
    {
        "id": "LB-3",
        "title": "Planta de neutralización, piscinas y balance hídrico",
        "query": (
            "¿Qué señala el expediente de Los Bronces Integrado sobre la planta de "
            "neutralización, estanques acumuladores, piscinas de agua recuperada "
            "y el balance de aguas?"
        ),
        "compound_bi": False,
    },
    {
        "id": "LB-4",
        "title": "Aguas Andinas, hidrología y bocatomas aguas abajo",
        "query": (
            "¿Qué observaciones e impugnaciones formuló Aguas Andinas sobre hidrología, "
            "hidrogeología y posibles afectaciones hacia las subcuencas y bocatomas "
            "aguas abajo en el expediente de Los Bronces Integrado?"
        ),
        "compound_bi": False,
    },
    {
        "id": "LB-6",
        "title": "BI + Expediente: Ficha portafolio + Estero San Francisco y glaciares",
        "query": (
            "¿Cuál es la inversión, vida útil, titular y estado de Los Bronces Integrado "
            "en el portafolio, y qué advertencias críticas aparecen en su expediente sobre "
            "el Estero San Francisco y los glaciares?"
        ),
        "compound_bi": True,
    },
]


def main() -> int:
    agent = SEIARAGAgentV2()
    passed = 0
    total = len(TEST_CASES)

    print("=" * 80)
    print("PRUEBAS EN VIVO — CONTINGENCIA MINA LOS BRONCES (SEIA RAG V2)")
    print("=" * 80)

    for case in TEST_CASES:
        t0 = time.time()
        answer, steps = agent.query(case["query"])
        elapsed = time.time() - t0

        errors: List[str] = []

        # 1. No debe bloquearse
        if any(bool(s.get("blocked", False)) for s in steps):
            errors.append("Consulta bloqueada inesperadamente por Guardrail.")

        # 2. Al menos un paso VectorRAG con filtro proyecto = 'Los Bronces Integrado' sin fallback_unfiltered
        vector_steps = [s for s in steps if s.get("agent") == "VectorRAG"]
        if not vector_steps:
            errors.append("No se ejecutó ningún paso VectorRAG.")
        else:
            has_exact_filter = any(
                "proyecto = 'Los Bronces Integrado'" in (s.get("filter_used") or "")
                and "fallback_unfiltered" not in (s.get("filter_used") or "")
                for s in vector_steps
            )
            if not has_exact_filter:
                filters_seen = [s.get("filter_used") for s in vector_steps]
                errors.append(
                    f"Ningún paso VectorRAG aplicó filtro exacto sin fallback. Vistos: {filters_seen}"
                )

            # 3. Fuentes no vacías con nombres reales de archivo origen (no genéricos 'Expediente —')
            all_sources = [src for s in vector_steps for src in (s.get("sources") or [])]
            if not all_sources:
                errors.append("VectorRAG retornó sources vacíos.")
            else:
                has_real_doc = any(
                    not str(src.get("doc", "")).startswith("Expediente — ")
                    for src in all_sources
                )
                if not has_real_doc:
                    errors.append(f"Las fuentes no muestran nombres reales de archivo: {all_sources[:3]}")

        # 4. Sin jerga interna
        for pat in FORBIDDEN_JARGON:
            if pat.search(answer):
                errors.append(f"Jerga interna detectada: {pat.pattern}")

        # 5. Caso compuesto: validar BIEngine + cifras exactas
        if case["compound_bi"]:
            bi_steps = [s for s in steps if s.get("agent") == "BIEngine"]
            if not bi_steps:
                errors.append("No se activó BIEngine en la consulta compuesta.")
            norm_ans = answer.replace(".", "").replace(",", "")
            if "3000" not in norm_ans:
                errors.append("La respuesta compuesta no incluye la inversión de 3000 MM USD.")
            if not re.search(r"\b14\b", answer):
                errors.append("La respuesta compuesta no incluye la vida útil de 14 años.")

        status = "PASS" if not errors else "FAIL"
        if not errors:
            passed += 1

        agents_summary = ", ".join(
            f"{s.get('agent')}({s.get('category')}, filter={s.get('filter_used')}, t={s.get('time_seconds')}s)"
            for s in steps
        )
        all_sources_docs = [
            f"{src.get('doc')} [{src.get('seccion')}, sim={src.get('score')}]"
            for s in steps
            for src in (s.get("sources") or [])
        ]

        print(f"\n[{status}] {case['id']} — {case['title']} ({elapsed:.2f}s)")
        print(f"  Agentes : {agents_summary}")
        print(f"  Fuentes ({len(all_sources_docs)}): {all_sources_docs[:5]}")
        if errors:
            print(f"  ERRORES : {errors}")
        snippet = answer.replace("\n", " ")[:480]
        print(f"  Respuesta (extracto): {snippet}...")

    print("\n" + "=" * 80)
    print(f"RESULTADO FINAL: {passed}/{total} casos aprobados")
    print("=" * 80)
    return 0 if passed == total else 1


if __name__ == "__main__":
    raise SystemExit(main())
