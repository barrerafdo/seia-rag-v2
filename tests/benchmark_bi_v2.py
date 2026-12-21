"""
Benchmark de preguntas BI difíciles de AUDITORIA_60_PREGUNTAS.md sobre V2.
Compara el ground truth determinístico de BIEngine frente a las respuestas
end-to-end de SEIARAGAgentV2.

Ejecución:
    python tests/benchmark_bi_v2.py
"""

import re
import sys
import time
from pathlib import Path
from typing import Callable, Dict, List

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.bi_engine import BIEngine
from core.rag_agent_v2 import SEIARAGAgentV2


def _normalize_number_str(text: str) -> str:
    """Elimina separadores de miles y normaliza decimales para comparar cifras en texto."""
    # Quita espacios finos o comas de miles estilo US (251,026.99 -> 251026.99)
    return text.replace(",", "")


def _contains_any_pattern(text: str, patterns: List[str]) -> bool:
    norm = _normalize_number_str(text.lower())
    return any(re.search(p, norm) for p in patterns)


def compute_ground_truth(bi: BIEngine) -> Dict[str, Dict]:
    """Calcula de forma determinística los valores exactos para Q8, Q9, Q10, Q37, Q56, Q58."""
    df = bi.df.copy()

    # Q8: Pareto 80/20
    df_sorted = df.sort_values("inversion_mm_usd", ascending=False).copy()
    total_inv = round(float(df_sorted["inversion_mm_usd"].fillna(0).sum()), 2)
    df_sorted["cum_inv"] = df_sorted["inversion_mm_usd"].fillna(0).cumsum()
    df_sorted["cum_pct"] = df_sorted["cum_inv"] / total_inv * 100
    pareto_count = int((df_sorted["cum_pct"] < 80.0).sum()) + 1
    top5_sum = round(float(df_sorted.head(5)["inversion_mm_usd"].fillna(0).sum()), 2)
    top5_pct = round(top5_sum / total_inv * 100, 2)

    # Q9: Nuevos vs Ampliaciones investment
    by_tipo = {r["grupo"]: r for r in bi.aggregate_by("tipo_proyecto", top_n=10)["records"]}
    nuevos_inv = by_tipo["Nuevo"]["inversion_total_mm_usd"]
    ampl_inv = by_tipo["Ampliación"]["inversion_total_mm_usd"]

    # Q10: Avg investment by estado
    by_estado = {r["grupo"]: r for r in bi.aggregate_by("estado_aprobacion", top_n=10)["records"]}
    aprob_avg = by_estado["Aprobado"]["inversion_promedio_mm_usd"]
    rech_avg = by_estado["Rechazado"]["inversion_promedio_mm_usd"]
    no_esp_avg = by_estado["No especificado"]["inversion_promedio_mm_usd"]

    # Q37: Desaladora vs no-desaladora avg investment
    has_desal = df["obras_principales"].apply(
        lambda lst: any("desal" in str(o).lower() for o in lst)
    )
    desal_inv_series = df.loc[has_desal, "inversion_mm_usd"].dropna()
    no_desal_inv_series = df.loc[~has_desal, "inversion_mm_usd"].dropna()
    desal_avg = round(float(desal_inv_series.mean()), 2) if len(desal_inv_series) else 0.0
    no_desal_avg = round(float(no_desal_inv_series.mean()), 2) if len(no_desal_inv_series) else 0.0

    # Q56: Top company by investment
    top_company = bi.aggregate_by("titular_empresa", top_n=1)["records"][0]

    # Q58: Avg vida util & longest project
    vida_avg = bi.get_portfolio_summary()["vida_util_promedio_anos"]
    longest_proj = bi.query_projects(sort_by="vida_util_anos", ascending=False, limit=1)["records"][0]

    return {
        "Q8": {
            "total_inv": total_inv,
            "pareto_count": pareto_count,
            "top5_sum": top5_sum,
            "top5_pct": top5_pct,
        },
        "Q9": {
            "nuevos_count": by_tipo["Nuevo"]["proyectos"],
            "nuevos_inv": nuevos_inv,
            "ampliaciones_count": by_tipo["Ampliación"]["proyectos"],
            "ampliaciones_inv": ampl_inv,
        },
        "Q10": {
            "aprobado_avg": aprob_avg,
            "rechazado_avg": rech_avg,
            "no_especificado_avg": no_esp_avg,
        },
        "Q37": {
            "desal_count": int(has_desal.sum()),
            "desal_avg": desal_avg,
            "no_desal_count": int((~has_desal).sum()),
            "no_desal_avg": no_desal_avg,
        },
        "Q56": {
            "top_company": top_company["grupo"],
            "top_company_inv": top_company["inversion_total_mm_usd"],
        },
        "Q58": {
            "vida_avg": vida_avg,
            "longest_project": longest_proj["proyecto"],
            "longest_years": longest_proj["vida_util_anos"],
        },
    }


def run_benchmark() -> int:
    bi = BIEngine()
    agent = SEIARAGAgentV2()
    gt = compute_ground_truth(bi)

    benchmarks: List[Dict] = [
        {
            "id": "Q8",
            "title": "Análisis de Pareto (80/20) de inversión",
            "question": (
                "Realiza un análisis de Pareto (80/20) sobre la inversión del portafolio: "
                "¿cuántos y cuáles proyectos concentran más del 80% de la inversión total?"
            ),
            "gt_summary": (
                f"Top {gt['Q8']['pareto_count']} proyectos = "
                f"${gt['Q8']['top5_sum']:,.2f} MM USD ({gt['Q8']['top5_pct']}% de ${gt['Q8']['total_inv']:,.2f} MM USD)"
            ),
            "validator": lambda ans: (
                _contains_any_pattern(ans, [r"204950", r"81\.64", r"81\.6", r"caserones"])
                and _contains_any_pattern(ans, [r"5\s+proyectos", r"cinco\s+proyectos", r"top\s*5", r"81\.6"])
            ),
        },
        {
            "id": "Q9",
            "title": "Inversión Proyectos Nuevos vs. Ampliaciones",
            "question": (
                "Compara la inversión total de los proyectos tipo Nuevo frente a los proyectos tipo Ampliación."
            ),
            "gt_summary": (
                f"Nuevo ({gt['Q9']['nuevos_count']} proy.): ${gt['Q9']['nuevos_inv']:,.2f} MM USD | "
                f"Ampliación ({gt['Q9']['ampliaciones_count']} proy.): ${gt['Q9']['ampliaciones_inv']:,.2f} MM USD"
            ),
            "validator": lambda ans: (
                _contains_any_pattern(ans, [r"24311\.06", r"24311"])
                and _contains_any_pattern(ans, [r"4927\.20", r"4927\.2"])
            ),
        },
        {
            "id": "Q10",
            "title": "Promedio de inversión por Estado de aprobación",
            "question": (
                "¿Cuál es la inversión promedio por estado de aprobación (Aprobado, Rechazado, No especificado)?"
            ),
            "gt_summary": (
                f"Aprobado: ${gt['Q10']['aprobado_avg']:,.2f} MM USD | "
                f"Rechazado: ${gt['Q10']['rechazado_avg']:,.2f} MM USD | "
                f"No especificado: ${gt['Q10']['no_especificado_avg']:,.2f} MM USD"
            ),
            "validator": lambda ans: (
                _contains_any_pattern(ans, [r"3407\.19"])
                and _contains_any_pattern(ans, [r"206\.00", r"206"])
                and _contains_any_pattern(ans, [r"1048\.00", r"1048"])
            ),
        },
        {
            "id": "Q37",
            "title": "Inversión promedio con desaladora vs. sin desaladora",
            "question": (
                "¿Cuál es la inversión promedio de los proyectos que incluyen planta desaladora/desalinizadora "
                "en comparación con los que no tienen desaladora?"
            ),
            "gt_summary": (
                f"Con desaladora ({gt['Q37']['desal_count']} proy.): avg ${gt['Q37']['desal_avg']:,.2f} MM USD | "
                f"Sin desaladora ({gt['Q37']['no_desal_count']} proy.): avg ${gt['Q37']['no_desal_avg']:,.2f} MM USD"
            ),
            "validator": lambda ans: (
                _contains_any_pattern(ans, [r"1728\.07", r"5400\.00", r"5400"])
            ),
        },
        {
            "id": "Q56",
            "title": "Titular/Empresa con mayor inversión",
            "question": "¿Qué titular o empresa concentra la mayor inversión total en el portafolio?",
            "gt_summary": (
                f"{gt['Q56']['top_company']} con ${gt['Q56']['top_company_inv']:,.2f} MM USD"
            ),
            "validator": lambda ans: (
                _contains_any_pattern(ans, [r"lumina\s+copper"])
                and _contains_any_pattern(ans, [r"185000"])
            ),
        },
        {
            "id": "Q58",
            "title": "Vida útil promedio y proyecto más largo",
            "question": (
                "¿Cuál es la vida útil promedio del portafolio y cuál es el proyecto con mayor vida útil?"
            ),
            "gt_summary": (
                f"Promedio: {gt['Q58']['vida_avg']:.2f} años | "
                f"Más largo: {gt['Q58']['longest_project']} ({gt['Q58']['longest_years']} años)"
            ),
            "validator": lambda ans: (
                _contains_any_pattern(ans, [r"20\.68"])
                and _contains_any_pattern(ans, [r"51(\.0)?\s*a[ñn]os"])
                and _contains_any_pattern(ans, [r"teniente", r"arsenicales"])
            ),
        },
    ]

    print("=" * 80)
    print("BENCHMARK BI V2 - PREGUNTAS DURAS DE AUDITORIA_60_PREGUNTAS.md")
    print("=" * 80)

    passed = 0
    for item in benchmarks:
        t0 = time.time()
        answer, steps = agent.query(item["question"])
        elapsed = round(time.time() - t0, 2)
        engines = [f"{s.get('agent')}({s.get('category')})" for s in steps]
        ok = bool(item["validator"](answer))
        if ok:
            passed += 1

        status = "PASS" if ok else "FAIL"
        print(f"\n[{status}] {item['id']} - {item['title']} ({elapsed}s)")
        print(f"  Motores : {', '.join(engines)}")
        print(f"  BI Exact: {item['gt_summary']}")
        snippet = answer.replace("\n", " ")[:240]
        print(f"  V2 Resp : {snippet}...")

    print("\n" + "=" * 80)
    print(f"RESULTADO FINAL: {passed} / {len(benchmarks)} PASSED")
    print("=" * 80)
    return 0 if passed == len(benchmarks) else 1


if __name__ == "__main__":
    raise SystemExit(run_benchmark())
