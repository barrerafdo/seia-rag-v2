"""
Batería de pruebas en vivo para los casos de contingencia de Mina Los Bronces
(Los Bronces Integrado — Anglo American Sur S.A.) sobre SEIA RAG V2 (sin BI).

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
            "¿Existían alertas previas, problemas de neutralización y cargos sancionatorios por "
            "drenaje ácido, aumento de metales pesados (cobre, hierro, manganeso, aluminio) o "
            "falta de entrega de información en el expediente de Los Bronces Integrado?"
        ),
        "compound_global": False,
    },
    {
        "id": "LB-2",
        "title": "Tranques Pérez Caldera, Estero San Francisco y rebalses",
        "query": (
            "¿Qué alertas y análisis de riesgo de rebalse, filtraciones o colapso existían sobre "
            "los tranques Pérez Caldera I y II en la cuenca del Estero San Francisco dentro del "
            "expediente de Los Bronces Integrado?"
        ),
        "compound_global": False,
    },
    {
        "id": "LB-3",
        "title": "Planta de neutralización, piscinas y balance hídrico",
        "query": (
            "¿Qué alertas u observaciones técnicas aparecen en el expediente de Los Bronces Integrado "
            "sobre la planta de neutralización, estanques acumuladores, piscinas de agua recuperada "
            "y el balance de aguas en época de deshielo?"
        ),
        "compound_global": False,
    },
    {
        "id": "LB-4",
        "title": "Aguas Andinas, hidrología y bocatomas aguas abajo",
        "query": (
            "¿Qué observaciones e impugnaciones formuló Aguas Andinas sobre hidrología, "
            "hidrogeología y posibles afectaciones hacia las subcuencas y bocatomas "
            "aguas abajo en el expediente de Los Bronces Integrado?"
        ),
        "compound_global": False,
    },
    {
        "id": "LB-6",
        "title": "Compuesta Global + Expediente: Portafolio + Estero San Francisco y glaciares",
        "query": (
            "¿Cuáles son los principales motivos de rechazo ambiental del portafolio completo "
            "y qué alertas críticas aparecen en el expediente de Los Bronces Integrado sobre "
            "el Estero San Francisco y los glaciares?"
        ),
        "compound_global": True,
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

        if any(bool(s.get("blocked", False)) for s in steps):
            errors.append("Consulta bloqueada inesperadamente por Guardrail.")

        exp_steps = [s for s in steps if s.get("agent") == "Expedientes"]
        if not exp_steps:
            errors.append("No se ejecutó ningún paso Expedientes.")
        else:
            has_exact_filter = any(
                "proyecto = 'Los Bronces Integrado'" in (s.get("filter_used") or "")
                and "fallback_unfiltered" not in (s.get("filter_used") or "")
                for s in exp_steps
            )
            if not has_exact_filter:
                filters_seen = [s.get("filter_used") for s in exp_steps]
                errors.append(
                    f"Ningún paso Expedientes aplicó filtro exacto sin fallback. Vistos: {filters_seen}"
                )

            all_sources = [src for s in exp_steps for src in (s.get("sources") or [])]
            if not all_sources:
                errors.append("Expedientes retornó sources vacíos.")
            elif not any(not str(src.get("doc", "")).startswith("Expediente — ") for src in all_sources):
                errors.append(f"Las fuentes no muestran nombres reales de archivo: {all_sources[:3]}")

        ver_steps = [s for s in steps if s.get("agent") == "Verificador"]
        if len(ver_steps) != 1:
            errors.append(f"Se esperaba 1 paso Verificador, se obtuvieron {len(ver_steps)}.")

        if case["compound_global"]:
            glb_steps = [s for s in steps if s.get("agent") == "ReporteConsolidado"]
            if not glb_steps:
                errors.append("No se activó ReporteConsolidado en la consulta compuesta.")

        for pat in FORBIDDEN_JARGON:
            if pat.search(answer):
                errors.append(f"Jerga interna detectada: {pat.pattern}")

        status = "PASS" if not errors else "FAIL"
        if not errors:
            passed += 1

        agents_summary = ", ".join(
            f"{s.get('agent')}({s.get('category')}, filter={s.get('filter_used')}, fb={s.get('feedback_from')}, t={s.get('time_seconds')}s)"
            for s in steps
        )
        all_sources_docs = [
            f"{src.get('doc')} [{src.get('seccion')}, sim={src.get('score')}]"
            for s in exp_steps
            for src in (s.get("sources") or [])
        ]

        print(f"\n[{status}] {case['id']} — {case['title']} ({elapsed:.2f}s)")
        print(f"  Pasos   : {agents_summary}")
        print(f"  Fuentes ({len(all_sources_docs)}): {all_sources_docs[:5]}")
        if errors:
            print(f"  ERRORES : {errors}")
        snippet = answer.replace("\n", " ")[:460]
        print(f"  Respuesta (extracto): {snippet}...")

    print("\n" + "=" * 80)
    print(f"RESULTADO FINAL: {passed}/{total} casos aprobados")
    print("=" * 80)
    return 0 if passed == total else 1


if __name__ == "__main__":
    raise SystemExit(main())
