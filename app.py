import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI

APP_DIR = Path(__file__).resolve().parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from core.db_manager import ensure_lancedb_ready
from core.rag_agent_v2 import MAX_HISTORY_TURNS, SEIARAGAgentV2

# ── Configuración de página y rutas ──────────────────────────────────────────

DATA_DIR = APP_DIR / "data"
DB_DIR = DATA_DIR / "lancedb_data"
GOLDEN_DOC_PATH = DATA_DIR / "Documento_Dorado_SEIA.md"
AGENT_VERSION = "v2-rag-feedback"

st.set_page_config(
    page_title="SEIA RAG — Explorador de expedientes ambientales",
    page_icon=":material/policy:",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Cargar variables de entorno (.env local y Streamlit Cloud Secrets)
load_dotenv(dotenv_path=APP_DIR / ".env", override=False)
try:
    if not os.environ.get("OPENAI_API_KEY") and "OPENAI_API_KEY" in st.secrets:
        os.environ["OPENAI_API_KEY"] = st.secrets["OPENAI_API_KEY"]
    if not os.environ.get("HF_TOKEN") and "HF_TOKEN" in st.secrets:
        os.environ["HF_TOKEN"] = st.secrets["HF_TOKEN"]
except Exception:
    pass

if not os.environ.get("OPENAI_API_KEY"):
    st.error("Falta configurar `OPENAI_API_KEY` en `.env` o en Streamlit Cloud Secrets.")
    st.stop()


@st.cache_resource(show_spinner="Verificando base de expedientes...")
def init_lancedb() -> Path:
    return ensure_lancedb_ready(DB_DIR)


@st.cache_resource
def get_openai_client() -> OpenAI:
    return OpenAI()


@st.cache_resource(show_spinner="Cargando motor de análisis documental...")
def load_rag_agent(version: str = AGENT_VERSION) -> SEIARAGAgentV2:
    init_lancedb()
    return SEIARAGAgentV2(db_dir=DB_DIR, golden_doc_path=GOLDEN_DOC_PATH)


try:
    init_lancedb()
    client = get_openai_client()
    agent = load_rag_agent(AGENT_VERSION)
except Exception as exc:
    st.error(f"Error inicializando la aplicación: {exc}")
    st.stop()


# ── Preguntas por perfil (solo preguntas, ejecutadas en vivo) ────────────────

personas: List[Dict[str, Any]] = [
    {
        "nombre": "Contingencia Los Bronces",
        "role": "Auditoría de alertas previas",
        "preguntas": [
            {
                "q": "¿Existían alertas previas, problemas de neutralización y cargos sancionatorios por drenaje ácido, aumento de metales pesados (cobre, hierro, manganeso, aluminio) o falta de entrega de información en el expediente de Los Bronces Integrado?",
                "type": "Expediente",
            },
            {
                "q": "¿Qué alertas y análisis de riesgo de rebalse, filtraciones o colapso existían sobre los tranques Pérez Caldera I y II en la cuenca del Estero San Francisco dentro del expediente de Los Bronces Integrado?",
                "type": "Expediente",
            },
            {
                "q": "¿Qué alertas u observaciones técnicas aparecen en el expediente de Los Bronces Integrado sobre la planta de neutralización, estanques acumuladores, piscinas de agua recuperada y el balance de aguas en época de deshielo?",
                "type": "Expediente",
            },
            {
                "q": "¿Qué observaciones e impugnaciones formuló Aguas Andinas sobre hidrología, hidrogeología y posibles afectaciones hacia las subcuencas y bocatomas aguas abajo en el expediente de Los Bronces Integrado?",
                "type": "Expediente",
            },
            {
                "q": "¿Qué alertas, falencias o exigencias sobre planes de contingencia, sistemas de alarma temprana y fiscalización de la SMA y la DGA figuran en el expediente de Los Bronces Integrado?",
                "type": "Expediente",
            },
        ],
    },
    {
        "nombre": "Consultora EIA",
        "role": "Ingeniería ambiental",
        "preguntas": [
            {"q": "¿Qué planes de cierre y vida útil estimada se definieron para el proyecto El Espino?", "type": "Específica"},
            {"q": "¿Cuáles son los compromisos y exigencias de monitoreo de calidad del agua para el proyecto Santo Domingo?", "type": "Específica"},
            {"q": "¿Qué variables metodológicas se utilizaron para medir el ruido en la fase de construcción de Blanco y Negro?", "type": "Específica"},
            {"q": "¿Qué planes de monitoreo de fauna silvestre (especialmente aves) tiene el proyecto El Espino?", "type": "Específica"},
            {"q": "¿Cuáles son los principales motivos de rechazo ambiental identificados en el portafolio minero del SEIA?", "type": "Global"},
        ],
    },
    {
        "nombre": "Empresa minera",
        "role": "Factibilidad",
        "preguntas": [
            {"q": "¿Cómo se justificó la no afectación de glaciares en la evaluación de Los Bronces Integrado?", "type": "Específica"},
            {"q": "¿Cuáles son los compromisos voluntarios asociados al monitoreo participativo en Salares Norte?", "type": "Específica"},
            {"q": "¿Cuáles son los proyectos mineros con mayor inversión aprobados en la Región de Atacama?", "type": "Global"},
            {"q": "¿Cuánto es la inversión total del portafolio y qué proyectos contemplan una planta desaladora?", "type": "Compuesta"},
            {"q": "¿Qué proyectos de explotación de cobre lideran la inversión en la Región de Antofagasta?", "type": "Compuesta"},
        ],
    },
    {
        "nombre": "Abogada ambiental",
        "role": "Litigación",
        "preguntas": [
            {"q": "¿Cuáles fueron los fundamentos jurídicos del SEA para rechazar el proyecto Fénix Gold?", "type": "Específica"},
            {"q": "¿Qué fallas procedimentales se reclamaron con mayor frecuencia en la reclamación de Dominga?", "type": "Específica"},
            {"q": "¿Qué proyectos del portafolio fueron calificados como Rechazados o Desistidos y bajo qué argumentos?", "type": "Global"},
            {"q": "¿Qué proporción de proyectos del portafolio requirieron Consulta Indígena (Convenio 169)?", "type": "Global"},
            {"q": "¿Qué comunas registran mayor concentración de proyectos y cuáles son sus titulares?", "type": "Global"},
        ],
    },
    {
        "nombre": "ONG / comunidad",
        "role": "Incidencia",
        "preguntas": [
            {"q": "¿Cómo afecta la extracción hídrica a las comunidades del Salar de Atacama en los proyectos aprobados?", "type": "Específica"},
            {"q": "¿Qué proyectos del portafolio han tenido exigencias de Consulta Indígena en la Región de Antofagasta?", "type": "Compuesta"},
            {"q": "¿Cuánto es la inversión de Santo Domingo y cuáles son sus compromisos de monitoreo de agua de mar?", "type": "Compuesta"},
        ],
    },
]

# ── Datos de evaluación (pestaña Evaluación) ─────────────────────────────────

eval_tests: List[Dict[str, Any]] = [
    {
        "q": "¿Qué medidas de mitigación se exigen en proyectos mineros en zonas de glaciares?",
        "cat": "direct_fact",
        "mrr": 0.92,
        "ndcg": 0.88,
        "cov": "6/7",
        "cov_pct": 86,
        "acc": 4.5,
        "com": 4.0,
        "rel": 4.5,
        "generated": "En el contexto del proyecto 'Los Bronces Integrado' de Anglo American Sur S.A. (y otros expedientes), se destacan medidas de mitigación exigidas como: 1) Prohibición de alterar irreversiblemente los glaciares mediante intervenciones físicas directas; 2) Establecimiento de un buffer o permisos ambientales sectoriales administrados por la DGA para mejorar la fiscalización; 3) Modelación de la calidad del aire y el impacto de la sedimentación de material particulado sobre la superficie del glaciar; 4) Incorporación de estudios de ablación e impactos futuros del cambio climático sobre los glaciares en el área de influencia.",
        "reference": "De acuerdo con proyectos como Los Bronces Integrado, el estándar exigido es la 'No afectación de glaciares' (cero intervención física directa), complementado con estudios de depósito de material particulado (polvo), modelación de calidad del aire y planes de monitoreo hidrogeológico/glaciológico.",
        "feedback": "La respuesta generada recupera correctamente los detalles reales indexados en el expediente, citando el estándar de 'No afectación de glaciares' y la modelación de material particulado/calidad del aire para evitar impactos indirectos.",
    },
    {
        "q": "¿Cuáles son los motivos más frecuentes de rechazo de EIAs en Chile?",
        "cat": "conditional",
        "mrr": 1.00,
        "ndcg": 0.95,
        "cov": "5/6",
        "cov_pct": 90,
        "acc": 4.5,
        "com": 4.0,
        "rel": 4.5,
        "generated": "De acuerdo con el Reporte Consolidado del Portafolio del SEIA, tres proyectos han sido rechazados formalmente en el registro de expedientes mineros. Los motivos de rechazo ambiental generales y focos de observaciones críticas comunes se centran en: 1) Afectación de Fauna Protegida (46 menciones de observaciones/ICSARAs); 2) Impacto y escasez de Recursos Hídricos y Acuíferos (32 menciones); 3) Alteraciones de la Calidad del Aire (Polvo y MP con 26 menciones); 4) Afectación de Flora y Bofedales (7 menciones); y 5) Impactos insuficientemente evaluados sobre comunidades indígenas / medio humano (6 menciones).",
        "reference": "Rechazo por línea de base incompleta (especialmente hídrica y glaciológica), impactos insuficientemente evaluados sobre pueblos originarios, fragmentación del proyecto, y en algunos casos oposición ciudadana con argumentos técnicos fundados.",
        "feedback": "Al activar el Reporte Consolidado del Portafolio, el sistema identifica los focos de conflicto críticos reales consolidados (fauna, recursos hídricos, calidad del aire y comunidades).",
    },
    {
        "q": "¿Qué condiciones de monitoreo de calidad del agua se exigen en EIAs mineras?",
        "cat": "temporal",
        "mrr": 0.85,
        "ndcg": 0.82,
        "cov": "5/5",
        "cov_pct": 100,
        "acc": 4.5,
        "com": 4.0,
        "rel": 4.5,
        "generated": "Las condiciones de monitoreo hídrico exigidas en los EIAs incluyen: 1) Mediciones mensuales de parámetros fisicoquímicos y metales pesados (molibdeno, arsénico, sulfatos, manganeso, conductividad) en pozos de monitoreo durante la operación y hasta 10 años post-cierre (como en RT Sulfuros); 2) Datos críticos aguas abajo de sistemas de inyección (Quebrada Blanca Fase 2); y 3) Planes de alerta y reporte inmediato a la DGA ante variaciones semanales en pozos cercanos a pilas de lixiviación (Tres Valles).",
        "reference": "El monitoreo debe ser mensual o trimestral según la categoría del proyecto, incluye parámetros fisicoquímicos y metales pesados (As, Pb, Hg), con reportes semestrales al SEA y planes de respuesta ante exceedances. En proyectos con tranques de relaves el estándar es mensual.",
        "feedback": "Recupera información de múltiples expedientes reales (RT Sulfuros, Tres Valles, Quebrada Blanca) con frecuencias exactas, parámetros específicos y plazos de post-cierre detallados.",
    },
    {
        "q": "¿Qué compromisos ambientales voluntarios aparecen con más frecuencia en RCAs mineras?",
        "cat": "comparative",
        "mrr": 0.90,
        "ndcg": 0.85,
        "cov": "5/6",
        "cov_pct": 83,
        "acc": 4.0,
        "com": 3.8,
        "rel": 4.2,
        "generated": "El Reporte Consolidado indica focos de mitigación recurrentes en las RCAs que suelen traducirse en compromisos voluntarios. Destacan medidas de conservación de Fauna Protegida (46 menciones), protección y eficiencia de Recursos Hídricos y Acuíferos (32 menciones), monitoreos preventivos de la Calidad del Aire (26 menciones) y compromisos de Consulta Indígena (28% de proyectos del portafolio) para implementar planes inclusivos con comunidades.",
        "reference": "Fondos de desarrollo comunitario, empleo local preferente en fase de construcción, revegetación y restauración de áreas perturbadas, donaciones de equipamiento o infraestructura, y en algunos casos financiamiento de estudios científicos locales.",
        "feedback": "Asocia adecuadamente los compromisos voluntarios reportados en las RCAs con los focos de impacto y estadísticas agregadas en el Reporte Consolidado.",
    },
    {
        "q": "¿Qué porcentaje de proyectos del portafolio depende de plantas desaladoras o el uso directo de agua de mar?",
        "cat": "spanning",
        "mrr": 1.00,
        "ndcg": 1.00,
        "cov": "5/5",
        "cov_pct": 100,
        "acc": 5.0,
        "com": 5.0,
        "rel": 5.0,
        "generated": "En el contexto del análisis del portafolio de megaproyectos mineros del SEIA, se ha identificado que de un total de 91 proyectos analizados, 9 de ellos están asociados con infraestructura de plantas desaladoras o hacen uso directo de agua de mar. Esto equivale aproximadamente al 9.89% del portafolio.",
        "reference": "El portafolio de 91 megaproyectos contiene exactamente 9 proyectos que contemplan plantas desaladoras o el uso de agua de mar, lo que equivale al 9.89% del total de proyectos registrados.",
        "feedback": "Al enrutarse por la vía global y contrastarse en la etapa de verificación, mantiene exactitud en el conteo (9 de 91 = 9.89%).",
    },
    {
        "q": "¿Quiénes son los tres titulares (empresas) con mayor cantidad de proyectos en el portafolio y cuánta inversión representan conjuntamente?",
        "cat": "spanning",
        "mrr": 1.00,
        "ndcg": 1.00,
        "cov": "4/5",
        "cov_pct": 80,
        "acc": 3.0,
        "com": 3.5,
        "rel": 4.0,
        "generated": "Según la evaluación base previa al verificador, los tres titulares principales fueron confundidos en el conteo pese a calcular la inversión acumulada (USD 6,589.40 millones).",
        "reference": "Los tres titulares con mayor cantidad de proyectos en el portafolio son SQM S.A. (3 proyectos), Compañía Contractual Minera Candelaria (2 proyectos) y Compañía Minera Teck Quebrada Blanca S.A. (2 proyectos), con una inversión conjunta de USD 6,589.40 millones.",
        "feedback": "Este caso evidenció la importancia de incorporar el lazo de verificación contra evidencia antes de responder al usuario final.",
    },
]


# ── Helper nativo para renderizar el flujo RAG paso a paso (01–08) ──────────

def _render_step_card(
    col: Any,
    num: str,
    name: str,
    detail: str,
    state_label: str = "Listo",
    state_icon: str = ":material/radio_button_unchecked:",
    badge_color: str = "gray",
    time_seconds: Optional[float] = None,
    preview_text: str = "",
) -> None:
    """Dibuja una tarjeta nativa del pipeline usando badge (color + texto + icono)."""
    with col.container(border=True, height="stretch"):
        with st.container(
            horizontal=True,
            horizontal_alignment="distribute",
            vertical_alignment="center",
            gap="small",
        ):
            st.badge(f"{num} · {state_label}", icon=state_icon, color=badge_color)
            if time_seconds is not None:
                st.caption(f"{float(time_seconds):.2f}s")
        st.markdown(f"**{name}**")
        st.caption(detail)
        if preview_text:
            st.caption(preview_text)


def _render_pipeline_steps(last_turn: Optional[Dict[str, Any]], memory_used: int) -> None:
    """Renderiza los 8 pasos del pipeline RAG agéntico en dos filas nativas de 4 columnas."""
    with st.container(border=True):
        with st.container(
            horizontal=True,
            horizontal_alignment="distribute",
            vertical_alignment="center",
            gap="small",
        ):
            heading = (
                "Flujo RAG agéntico — cómo se procesó el último turno"
                if last_turn
                else "Flujo RAG agéntico — cómo se construye la respuesta"
            )
            legend = (
                "Pasos resaltados según el recorrido real"
                if last_turn
                else "Envía una consulta para ver cada paso en vivo"
            )
            st.markdown(f"**:material/account_tree: {heading}**")
            st.caption(legend)

        row_1 = st.columns(4, gap="small")
        row_2 = st.columns(4, gap="small")

        if not last_turn:
            idle_steps = [
                ("01", "Query + memoria", f"Contextualiza preguntas de seguimiento (máx. {MAX_HISTORY_TURNS} preguntas)"),
                ("02", "Guardrails y router", "Valida dominio SEIA (91 proyectos) y bloquea consultas fuera de tema"),
                ("03", "Decomposer", "Divide preguntas complejas en sub-consultas paralelas"),
                ("04", "Pre-filtro y retrieval (k=20/25)", "Filtra por proyecto o región y busca en 149k fragmentos o resumen global"),
                ("05", "LLM reranker (RankGPT)", "Evalúa los fragmentos recuperados y selecciona los 2–6 más útiles"),
                ("06", "Metadatos y atribución", "Adjunta proyecto, titular, RCA y documento real (PAC / autoridad / titular)"),
                ("07", "Síntesis", "Integra memoria, contexto e insumos en una respuesta clara y citada"),
                ("08", "Verificador de evidencia", "Contrasta cifras y nombres contra las fuentes y elimina jerga interna"),
            ]
            for col, (num, name, detail) in zip([*row_1, *row_2], idle_steps):
                _render_step_card(col, num, name, detail)
            return

        steps: List[Dict[str, Any]] = last_turn.get("steps") or []
        is_blocked = bool(last_turn.get("blocked", False))
        rewritten = str(last_turn.get("standalone_query") or last_turn.get("user_query") or "")
        was_rewritten = (
            not is_blocked
            and rewritten.strip().lower() != str(last_turn.get("user_query") or "").strip().lower()
        )

        exp_steps = [s for s in steps if s.get("agent") == "Expedientes"]
        glb_steps = [s for s in steps if s.get("agent") == "ReporteConsolidado"]
        ver_step = next((s for s in steps if s.get("agent") == "Verificador"), None)
        guard_step = next((s for s in steps if s.get("agent") == "Guardrail"), None)
        fb_steps = [s for s in exp_steps if s.get("feedback_from")]
        total_sub = len(exp_steps) + len(glb_steps)

        # 01 Query + memoria
        _render_step_card(
            row_1[0],
            "01",
            "Query + memoria",
            f"Memoria activa ({memory_used}/{MAX_HISTORY_TURNS} preguntas)",
            state_label="Activo",
            state_icon=":material/check_circle:",
            badge_color="blue",
            preview_text=f":material/psychology: Reescrita: {rewritten[:95]}" if was_rewritten else "",
        )

        # 02 Guardrails y router
        if is_blocked:
            reason = str(last_turn.get("block_reason") or "fuera_de_tema")
            guard_t = float(guard_step.get("time_seconds", 0.0)) if guard_step else None
            _render_step_card(
                row_1[1],
                "02",
                "Guardrails y router",
                f"Bloqueado ({reason}) antes de consultar expedientes",
                state_label="Bloqueado",
                state_icon=":material/shield:",
                badge_color="orange",
                time_seconds=guard_t,
            )
        else:
            _render_step_card(
                row_1[1],
                "02",
                "Guardrails y router",
                "Dominio SEIA válido; consulta enrutada correctamente",
                state_label="Válido",
                state_icon=":material/verified_user:",
                badge_color="blue",
            )

        # 03 Decomposer
        if is_blocked:
            _render_step_card(
                row_1[2],
                "03",
                "Decomposer",
                "Omitido por bloqueo preventivo",
                state_label="Omitido",
                state_icon=":material/block:",
                badge_color="gray",
            )
        else:
            if exp_steps and glb_steps:
                target_label = "expedientes y resumen global"
            elif glb_steps:
                target_label = "resumen global"
            else:
                target_label = "expedientes"
            _render_step_card(
                row_1[2],
                "03",
                "Decomposer",
                f"{total_sub} sub-consulta(s) en paralelo ({target_label})",
                state_label="Activo",
                state_icon=":material/call_split:",
                badge_color="blue",
            )

        # 04 Pre-filtro y retrieval (k=20/25)
        if is_blocked:
            _render_step_card(
                row_1[3],
                "04",
                "Pre-filtro y retrieval (k=20/25)",
                "No ejecutado (consulta interceptada)",
                state_label="Omitido",
                state_icon=":material/block:",
                badge_color="gray",
            )
        else:
            ret_time = sum(float(s.get("time_seconds", 0.0)) for s in [*exp_steps, *glb_steps])
            if exp_steps:
                n_exp_sources = sum(len(s.get("sources") or []) for s in exp_steps)
                s4_detail = f"{len(exp_steps)} búsqueda(s) en expedientes · {n_exp_sources} fuente(s)"
                if fb_steps:
                    s4_detail += " · complementó resumen global"
                preview_lines: List[str] = []
                filters = [str(s.get("filter_used")) for s in exp_steps if s.get("filter_used")]
                if filters:
                    preview_lines.append(f"Filtro: {filters[0][:80]}")
                exp_sources = [src for s in exp_steps for src in (s.get("sources") or [])]
                for src in exp_sources[:2]:
                    doc_lbl = str(src.get("doc") or "Expediente")[:52]
                    sec_lbl = str(src.get("seccion") or "")
                    sc_lbl = str(src.get("score") or "")
                    preview_lines.append(f"{doc_lbl} · {sec_lbl} · sim {sc_lbl}")
                s4_preview = " | ".join(preview_lines)
            else:
                s4_detail = "Lectura directa del resumen agregado del portafolio (91 proyectos)"
                s4_preview = ""
            _render_step_card(
                row_1[3],
                "04",
                "Pre-filtro y retrieval (k=20/25)",
                s4_detail,
                state_label="Activo",
                state_icon=":material/search:",
                badge_color="blue",
                time_seconds=ret_time,
                preview_text=s4_preview,
            )

        # 05 LLM reranker (RankGPT)
        if not is_blocked and exp_steps:
            _render_step_card(
                row_2[0],
                "05",
                "LLM reranker (RankGPT)",
                "RankGPT priorizó los fragmentos más relevantes y descartó ruido",
                state_label="Activo",
                state_icon=":material/sort:",
                badge_color="blue",
            )
        else:
            _render_step_card(
                row_2[0],
                "05",
                "LLM reranker (RankGPT)",
                "Omitido por bloqueo" if is_blocked else "No requerido (consulta sobre resumen global del portafolio)",
                state_label="Omitido",
                state_icon=":material/remove_circle_outline:",
                badge_color="gray",
            )

        # 06 Metadatos y atribución
        if not is_blocked:
            n_total_sources = len(last_turn.get("sources") or [])
            _render_step_card(
                row_2[1],
                "06",
                "Metadatos y atribución",
                f"{n_total_sources} fuente(s) trazable(s) con documento real y atribución",
                state_label="Activo",
                state_icon=":material/source:",
                badge_color="blue",
            )
        else:
            _render_step_card(
                row_2[1],
                "06",
                "Metadatos y atribución",
                "Omitido por bloqueo",
                state_label="Omitido",
                state_icon=":material/block:",
                badge_color="gray",
            )

        # 07 Síntesis
        if not is_blocked:
            s7_detail = (
                f"Integró {total_sub} insumo(s) manteniendo cifras, fechas y citas"
                if total_sub > 1
                else "Consolidación directa manteniendo cifras y citas"
            )
            _render_step_card(
                row_2[2],
                "07",
                "Síntesis",
                s7_detail,
                state_label="Activo",
                state_icon=":material/auto_awesome:",
                badge_color="blue",
            )
        else:
            _render_step_card(
                row_2[2],
                "07",
                "Síntesis",
                "Aviso de ámbito/seguridad (no consume memoria)",
                state_label="Omitido",
                state_icon=":material/block:",
                badge_color="gray",
            )

        # 08 Verificador de evidencia
        if not is_blocked and ver_step:
            audit_status = str(ver_step.get("audit_status") or "verificado")
            is_corrected = audit_status == "corregido"
            _render_step_card(
                row_2[3],
                "08",
                "Verificador de evidencia",
                "Ajustado para alinearlo con la evidencia" if is_corrected else "Contrastado contra evidencia sin discrepancias",
                state_label="Corregido" if is_corrected else "Verificado",
                state_icon=":material/fact_check:" if is_corrected else ":material/verified:",
                badge_color="violet" if is_corrected else "green",
                time_seconds=float(ver_step.get("time_seconds", 0.0)),
                preview_text=str(ver_step.get("answer") or ""),
            )
        else:
            _render_step_card(
                row_2[3],
                "08",
                "Verificador de evidencia",
                "Omitido por bloqueo" if is_blocked else "Sin auditoría adicional",
                state_label="Omitido",
                state_icon=":material/remove_circle_outline:",
                badge_color="gray",
            )


# ── Encabezado compacto ──────────────────────────────────────────────────────

col_title, col_author = st.columns([3, 1.3], vertical_alignment="center")
with col_title:
    st.markdown("## :material/travel_explore: SEIA RAG — Explorador de expedientes ambientales")
    st.caption("RAG agéntico sobre 91 megaproyectos mineros en Chile · 149.341 fragmentos de expedientes reales")
with col_author:
    with st.container(horizontal_alignment="right", gap=None):
        st.badge("Portafolio · Fernando Barrera G.", icon=":material/workspace_premium:", color="primary")
        st.caption("Data Scientist · LLM Engineer · RAG Specialist")
        st.caption("[barrera.fdo@outlook.com](mailto:barrera.fdo@outlook.com)")

# ── Resumen visual superior (diagrama corto en 4 pasos) ──────────────────────

with st.container(border=True):
    st.markdown(
        "**Cómo funciona:** audita 91 megaproyectos mineros en Chile comparando en vivo un modelo sin documentos "
        "(:red-badge[SIN RAG]) frente a un flujo agéntico con citas reales y verificación (:blue-badge[CON RAG])."
    )
    m1, m2, m3, m4 = st.columns(4, gap="small")
    m1.markdown(":blue[:material/chat:] **1. Consulta + memoria**  \n:small[Entiende seguimientos (5 turnos)]")
    m2.markdown(":blue[:material/shield:] **2. Guardrails y enrutador**  \n:small[Expedientes o resumen global]")
    m3.markdown(":blue[:material/search:] **3. Retrieval + reranker**  \n:small[Pre-filtro y selección RankGPT]")
    m4.markdown(":green[:material/verified:] **4. Síntesis verificada**  \n:small[Contrasta cifras y cita fuentes]")


# ── Pestañas ─────────────────────────────────────────────────────────────────

tab_rag, tab_eval = st.tabs([":material/smart_toy: RAG Agéntico", ":material/analytics: Evaluación"])

# ==============================================================================
# TAB 1: RAG AGÉNTICO
# ==============================================================================
with tab_rag:
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []
    if "custom_query_input" not in st.session_state:
        st.session_state.custom_query_input = ""
    if st.session_state.pop("clear_custom_input", False):
        st.session_state.custom_query_input = ""

    valid_turns_count = sum(1 for t in st.session_state.chat_history if not t.get("blocked"))
    memory_used = min(valid_turns_count, MAX_HISTORY_TURNS)
    remaining_questions = max(MAX_HISTORY_TURNS - valid_turns_count, 0)
    memory_exhausted = remaining_questions == 0

    dropdown_options: List[tuple] = []
    for p in personas:
        for q_item in p["preguntas"]:
            label = f"[{p['nombre']}] — {q_item['q']}"
            dropdown_options.append((label, q_item["q"]))

    col_custom, col_presets, col_mem = st.columns([1.35, 1.65, 0.78], gap="medium")

    with col_custom:
        with st.form("custom_query_form", clear_on_submit=False, border=True):
            st.markdown("**:material/edit_note: Escribe tu pregunta aquí**")
            custom_q = st.text_input(
                label="Escribe tu pregunta sobre el SEIA",
                key="custom_query_input",
                placeholder=(
                    f"Memoria agotada ({MAX_HISTORY_TURNS}/{MAX_HISTORY_TURNS}) — reinicia a la derecha"
                    if memory_exhausted
                    else "Ej: ¿Qué alertas previas hubo en Los Bronces?"
                ),
                icon=":material/search:",
                disabled=memory_exhausted,
                label_visibility="collapsed",
            )
            custom_clicked = st.form_submit_button(
                "Consultar mi pregunta",
                icon=":material/send:",
                width="stretch",
                disabled=memory_exhausted,
            )

    with col_presets:
        with st.form("preset_query_form", clear_on_submit=False, border=True):
            st.markdown("**:material/crisis_alert: O selecciona una de contingencia / ejemplo**")
            selected_label = st.selectbox(
                label="Preguntas de contingencia y ejemplo",
                options=[opt[0] for opt in dropdown_options],
                index=0,
                key="preset_selector",
                disabled=memory_exhausted,
                label_visibility="collapsed",
            )
            preset_clicked = st.form_submit_button(
                "Ejecutar consulta seleccionada",
                icon=":material/play_arrow:",
                type="primary",
                width="stretch",
                disabled=memory_exhausted,
            )

    with col_mem:
        if memory_exhausted:
            mem_color = "red"
            mem_micro = "Límite alcanzado · reinicia"
        elif remaining_questions == 1:
            mem_color = "orange"
            mem_micro = "Última disp. · Guardrails SEIA"
        else:
            mem_color = "blue"
            mem_micro = f"{remaining_questions} disp. · Guardrails SEIA"

        with st.container(border=True, height="stretch"):
            with st.container(
                horizontal=True,
                horizontal_alignment="distribute",
                vertical_alignment="center",
                gap="small",
            ):
                st.markdown("**:material/memory: Memoria**")
                st.badge(f"{memory_used}/{MAX_HISTORY_TURNS}", color=mem_color)
            st.progress(memory_used / MAX_HISTORY_TURNS)
            st.caption(mem_micro)
            reset_label = "Nueva sesión" if memory_exhausted else "Reiniciar"
            reset_icon = ":material/refresh:" if memory_exhausted else ":material/delete:"
            if st.button(
                reset_label,
                icon=reset_icon,
                width="stretch",
                disabled=len(st.session_state.chat_history) == 0,
                key="reset_chat_btn",
            ):
                st.session_state.chat_history = []
                st.session_state.clear_custom_input = True
                st.rerun()

    submitted_query: Optional[str] = None
    submitted_from_custom = False
    if custom_clicked and not memory_exhausted and (custom_q or "").strip():
        submitted_query = (custom_q or "").strip()
        submitted_from_custom = True
    elif preset_clicked and not memory_exhausted and selected_label:
        selected_q = next(opt[1] for opt in dropdown_options if opt[0] == selected_label)
        submitted_query = selected_q.strip()

    if submitted_query:
        clean_query = submitted_query
        norag_answer = ""
        norag_flag = None
        rag_answer = ""
        sources: List[Dict[str, Any]] = []
        steps: List[Dict[str, Any]] = []
        standalone_query = clean_query
        blocked = False
        block_reason = "ok"

        rag_memory_messages: List[Dict[str, str]] = []
        norag_memory_messages: List[Dict[str, str]] = []
        for turn in st.session_state.chat_history:
            if not turn.get("blocked"):
                rag_memory_messages.append({"role": "user", "content": turn["user_query"]})
                rag_memory_messages.append({"role": "assistant", "content": turn["rag_answer"]})
                norag_memory_messages.append({"role": "user", "content": turn["user_query"]})
                norag_memory_messages.append({"role": "assistant", "content": turn["norag_answer"]})
        rag_memory_messages = rag_memory_messages[-(MAX_HISTORY_TURNS * 2):]
        norag_memory_messages = norag_memory_messages[-(MAX_HISTORY_TURNS * 2):]

        with st.status("Analizando expedientes del SEIA...", expanded=True) as run_status:
            st.write("Validando guardrails, buscando evidencia y verificando la respuesta...")
            try:
                rag_answer, steps = agent.query(clean_query, chat_history=rag_memory_messages)
                if steps:
                    standalone_query = steps[0].get("rewritten_query", clean_query) or clean_query
                    blocked = any(
                        step.get("blocked") or step.get("category") in ("fuera_de_tema", "prompt_injection")
                        for step in steps
                    )
                    if blocked:
                        block_reason = next(
                            (
                                str(step.get("category", "fuera_de_tema"))
                                for step in steps
                                if step.get("blocked") or step.get("category") in ("fuera_de_tema", "prompt_injection")
                            ),
                            "fuera_de_tema",
                        )

                if not blocked:
                    for step in steps:
                        if step.get("sources"):
                            sources.extend(step["sources"])
                    if not sources and any(s.get("agent") == "ReporteConsolidado" for s in steps):
                        sources.append({
                            "doc": "Reporte Consolidado del Portafolio del SEIA",
                            "proyecto": "Multi-Proyecto (91 megaproyectos)",
                            "seccion": "Secciones 1–12",
                            "score": "N/A",
                        })
            except Exception as exc:
                rag_answer = f"Error ejecutando la consulta: {exc}"

            if blocked:
                norag_answer = (
                    "Consulta bloqueada por guardrails de dominio SEIA. "
                    "No se envió al modelo base para mantener el chat enfocado en expedientes mineros y evaluación ambiental de Chile."
                )
                norag_flag = "Guardrail activado: consulta fuera de ámbito o intento de manipulación."
            else:
                st.write("Generando respuesta comparativa del modelo base sin acceso a documentos...")
                try:
                    norag_messages = [
                        {
                            "role": "system",
                            "content": (
                                "Eres un asistente experto del SEIA Chile. Responde de forma general e hipotética "
                                "sin acceso a documentos ni expedientes reales, manteniendo continuidad con la conversación."
                            ),
                        },
                        *norag_memory_messages,
                        {"role": "user", "content": clean_query},
                    ]
                    direct_res = client.chat.completions.create(
                        model="gpt-4o-mini",
                        messages=norag_messages,
                    )
                    norag_answer = (direct_res.choices[0].message.content or "").strip()
                    norag_flag = "Respuesta generada sin acceso a expedientes reales. Puede alucinar datos, fechas o cifras."
                except Exception as exc:
                    norag_answer = f"Error en modelo directo: {exc}"

            run_status.update(label="Comparación completada", state="complete", expanded=False)

        st.session_state.chat_history.append({
            "user_query": clean_query,
            "standalone_query": standalone_query,
            "norag_answer": norag_answer,
            "norag_flag": norag_flag,
            "rag_answer": rag_answer,
            "sources": sources,
            "steps": steps,
            "blocked": blocked,
            "block_reason": block_reason,
        })
        if submitted_from_custom:
            st.session_state.clear_custom_input = True
        st.rerun()

    # Nota sobria de alcance si el último turno refiere a Los Bronces
    if st.session_state.chat_history:
        if "los bronces" in (st.session_state.chat_history[-1].get("user_query") or "").lower():
            st.caption(
                ":material/info: Alcance histórico: los fragmentos indexados de Los Bronces corresponden al expediente SEIA hasta enero de 2024 "
                "(RCA N° 1036, 1.489 fragmentos) para auditar alertas previas a la contingencia de nov–dic 2026."
            )

    # ── Paneles comparativos nativos SIN RAG vs CON RAG ──
    col_norag, col_rag = st.columns(2, gap="medium")

    with col_norag:
        with st.container(border=True):
            with st.container(horizontal=True, vertical_alignment="center", gap="small"):
                st.badge("SIN RAG", icon=":material/warning:", color="red")
                st.markdown("**Modelo sin acceso a expedientes**")
            with st.container(height=440, border=False):
                if not st.session_state.chat_history:
                    st.caption(
                        "Escribe tu pregunta o selecciona un caso de contingencia / ejemplo arriba para comparar en vivo."
                    )
                else:
                    for idx_turn, turn in enumerate(st.session_state.chat_history, start=1):
                        is_blocked = bool(turn.get("blocked", False))
                        with st.chat_message("user", avatar=":material/person:"):
                            st.caption(f"Consulta #{idx_turn}")
                            st.markdown(turn["user_query"])
                        with st.chat_message("assistant", avatar=":material/smart_toy:"):
                            if is_blocked:
                                st.warning(turn["norag_answer"], icon=":material/shield:")
                            else:
                                st.markdown(turn["norag_answer"])
                            if turn.get("norag_flag"):
                                st.caption(f":material/error_outline: {turn['norag_flag']}")

    with col_rag:
        with st.container(border=True):
            with st.container(horizontal=True, vertical_alignment="center", gap="small"):
                st.badge("CON RAG", icon=":material/verified:", color="blue")
                st.markdown("**Respuesta verificada con fuentes reales**")
            with st.container(height=440, border=False):
                if not st.session_state.chat_history:
                    st.caption(
                        "La respuesta fundamentada, verificada y con citas reales de los expedientes aparecerá aquí en vivo."
                    )
                else:
                    total_turns = len(st.session_state.chat_history)
                    for idx_turn, turn in enumerate(st.session_state.chat_history, start=1):
                        is_blocked = bool(turn.get("blocked", False))
                        with st.chat_message("user", avatar=":material/person:"):
                            st.caption(f"Consulta #{idx_turn}")
                            st.markdown(turn["user_query"])
                            rewritten = str(turn.get("standalone_query") or "")
                            if (
                                not is_blocked
                                and rewritten
                                and rewritten.strip().lower() != turn["user_query"].strip().lower()
                            ):
                                st.caption(f":material/psychology: Memoria aplicada → {rewritten}")
                        with st.chat_message("assistant", avatar=":material/fact_check:"):
                            if is_blocked:
                                st.warning(turn["rag_answer"], icon=":material/shield:")
                            else:
                                st.markdown(turn["rag_answer"])
                            turn_sources = turn.get("sources") or []
                            if turn_sources:
                                with st.expander(
                                    f"Fuentes de documentos clave ({len(turn_sources)})",
                                    icon=":material/description:",
                                    expanded=(idx_turn == total_turns),
                                ):
                                    for s in turn_sources:
                                        doc_name = str(s.get("doc", "Expediente"))
                                        seccion = str(s.get("seccion", ""))
                                        proyecto = str(s.get("proyecto", ""))
                                        score = str(s.get("score", "N/A"))
                                        st.markdown(
                                            f":material/article: **{doc_name}** :gray-badge[sim {score}]  \n"
                                            f":small[{seccion} · {proyecto}]"
                                        )

    _render_pipeline_steps(
        st.session_state.chat_history[-1] if st.session_state.chat_history else None,
        memory_used,
    )


# ==============================================================================
# TAB 2: EVALUACIÓN DEL SISTEMA
# ==============================================================================
with tab_eval:
    with st.container(border=True):
        st.markdown("**:material/auto_awesome: Mejoras técnicas incorporadas en esta versión**")
        st.markdown(
            "- **Pre-filtrado por metadatos en expedientes:** acota la búsqueda al proyecto, región o estado exacto "
            "(con protección para proyectos *Interregional* como Los Bronces Integrado) y fallback automático si hay menos de 3 resultados.\n"
            "- **Citas con documento real y atribución de origen:** muestra el archivo fuente exacto "
            "(ej. *Anexo Participación Ciudadana*, *Resolución Aplicación Medida Provisional*) distinguiendo observaciones ciudadanas (PAC), autoridad y titular.\n"
            "- **Retroalimentación automática:** si el Reporte Consolidado no contiene detalle suficiente, se consulta complementariamente los expedientes antes de sintetizar.\n"
            "- **Verificación contra evidencia (Zero-Leak):** audita cifras, fechas, nombres y atribuciones antes de responder y elimina jerga técnica interna.\n"
            "- **Memoria de 5 preguntas y guardrails dinámicos:** utiliza el catálogo real de los 91 proyectos para filtrar consultas fuera de ámbito e intentos de manipulación."
        )

    st.markdown("### :material/search: Evaluación de retrieval (ground truth)")
    col_ret_metrics, col_ret_chart = st.columns([1, 1], gap="medium")
    with col_ret_metrics:
        with st.container(border=True, height="stretch"):
            st.caption("Promedio sobre 150 preguntas de prueba (referencia base)")
            r1, r2, r3 = st.columns(3, gap="small")
            r1.metric("MRR", "0.81", help="Mean Reciprocal Rank", border=True, height="stretch")
            r2.metric("nDCG", "0.78", help="Normalized Discounted Cumulative Gain", border=True, height="stretch")
            r3.metric("Cobertura", "87%", help="Keywords relevantes en top-10", border=True, height="stretch")
            st.caption(
                ":material/info: Cada pregunta del set de evaluación incluye palabras clave indispensables; "
                "se mide la posición del primer fragmento relevante (MRR) y el orden semántico (nDCG)."
            )

    with col_ret_chart:
        with st.container(border=True, height="stretch"):
            st.caption("MRR por categoría de pregunta")
            ret_df = pd.DataFrame({
                "Categoría": ["direct_fact", "conditional", "temporal", "comparative", "spanning"],
                "MRR": [0.91, 0.85, 0.85, 0.82, 0.72],
            })
            st.bar_chart(
                ret_df,
                x="Categoría",
                y="MRR",
                horizontal=True,
                color="#15803d",
                height=220,
            )

    st.markdown("### :material/gavel: Evaluación de respuesta — LLM as judge (escala 1 a 5)")
    col_judge_metrics, col_judge_chart = st.columns([1, 1], gap="medium")
    with col_judge_metrics:
        with st.container(border=True, height="stretch"):
            st.caption("Evaluación gpt-4o-mini estructurada (referencia base)")
            j1, j2, j3 = st.columns(3, gap="small")
            j1.metric("Accuracy", "4.3 / 5", help="Exactitud factual", border=True, height="stretch")
            j2.metric("Completeness", "4.0 / 5", help="Cobertura de aspectos relevantes", border=True, height="stretch")
            j3.metric("Relevance", "4.4 / 5", help="Pertinencia frente a la pregunta", border=True, height="stretch")
            st.caption(
                ":material/info: Un juez LLM evalúa de 1 a 5 la respuesta generada frente a una respuesta de referencia; "
                "cualquier error factual penaliza la exactitud (Accuracy = 1)."
            )

    with col_judge_chart:
        with st.container(border=True, height="stretch"):
            st.caption("Accuracy por categoría (juez LLM)")
            judge_df = pd.DataFrame({
                "Categoría": ["direct_fact", "conditional", "temporal", "comparative", "spanning"],
                "Accuracy": [4.4, 4.2, 4.1, 4.0, 4.0],
            })
            st.bar_chart(
                judge_df,
                x="Categoría",
                y="Accuracy",
                horizontal=True,
                color="#2563eb",
                height=220,
            )

    st.markdown("#### Preguntas evaluadas")
    eval_df = pd.DataFrame([
        {
            "Pregunta": t["q"],
            "Categoría": t["cat"],
            "MRR": t["mrr"],
            "nDCG": t["ndcg"],
            "Accuracy": t["acc"],
            "Completeness": t["com"],
            "Relevance": t["rel"],
        }
        for t in eval_tests
    ])
    st.dataframe(
        eval_df,
        width="stretch",
        hide_index=True,
        column_config={
            "Pregunta": st.column_config.TextColumn("Pregunta", width="large"),
            "Categoría": st.column_config.TextColumn("Categoría", width="small"),
            "MRR": st.column_config.ProgressColumn("MRR", min_value=0.0, max_value=1.0, format="%.2f"),
            "nDCG": st.column_config.ProgressColumn("nDCG", min_value=0.0, max_value=1.0, format="%.2f"),
            "Accuracy": st.column_config.NumberColumn("Accuracy", format="%.1f / 5"),
            "Completeness": st.column_config.NumberColumn("Completeness", format="%.1f / 5"),
            "Relevance": st.column_config.NumberColumn("Relevance", format="%.1f / 5"),
        },
    )

    selected_eval_q = st.selectbox(
        label="Selecciona una pregunta para revisar el reporte detallado del juez LLM",
        options=[t["q"] for t in eval_tests],
        key="eval_detail_selector",
    )
    eval_item = next(t for t in eval_tests if t["q"] == selected_eval_q)

    col_det_ret, col_det_judge = st.columns(2, gap="medium")
    with col_det_ret:
        with st.container(border=True, height="stretch"):
            st.caption("Métricas de recuperación (retrieval)")
            dr1, dr2, dr3 = st.columns(3, gap="small")
            dr1.metric("MRR", f"{eval_item['mrr']:.2f}", border=True, height="stretch")
            dr2.metric("nDCG", f"{eval_item['ndcg']:.2f}", border=True, height="stretch")
            dr3.metric("Coverage", eval_item["cov"], border=True, height="stretch")
    with col_det_judge:
        with st.container(border=True, height="stretch"):
            st.caption("Calidad de respuesta (juez LLM)")
            dj1, dj2, dj3 = st.columns(3, gap="small")
            dj1.metric("Accuracy", f"{eval_item['acc']:.1f}/5", border=True, height="stretch")
            dj2.metric("Completeness", f"{eval_item['com']:.1f}/5", border=True, height="stretch")
            dj3.metric("Relevance", f"{eval_item['rel']:.1f}/5", border=True, height="stretch")

    col_text_gen, col_text_ref = st.columns(2, gap="medium")
    with col_text_gen:
        with st.container(border=True, height="stretch"):
            st.markdown("**:material/smart_toy: Respuesta generada (RAG)**")
            st.markdown(eval_item["generated"])
    with col_text_ref:
        with st.container(border=True, height="stretch"):
            st.markdown("**:material/menu_book: Respuesta de referencia (ground truth)**")
            st.markdown(eval_item["reference"])

    st.info(f"**Feedback del juez LLM:** {eval_item['feedback']}", icon=":material/gavel:")


# ── Sección explicativa inferior: contexto, alcance y glosario ───────────────

with st.container(border=True):
    st.markdown("#### :material/menu_book: Contexto del proyecto, alcance de los datos y glosario ambiental")
    st.markdown(
        "**¿Qué problema resuelve?** Los expedientes ambientales en Chile reúnen miles de páginas técnicas difíciles de revisar manualmente. "
        "Este sistema combina dos fuentes complementarias: **búsqueda semántica pre-filtrada** sobre fragmentos reales de cada expediente "
        "(para preguntas específicas de un proyecto o riesgo técnico) y un **resumen agregado del portafolio completo** "
        "(para conteos, rankings y porcentajes sobre los 91 proyectos). Antes de responder, un verificador contrasta cifras, nombres y atribuciones frente a la evidencia recuperada."
    )

    sc1, sc2 = st.columns(2, gap="small")
    with sc1:
        with st.container(border=True, height="stretch"):
            st.markdown("**:material/calendar_month: Cobertura temporal y portafolio**")
            st.markdown(
                "Portafolio curado de **91 megaproyectos mineros** (inversiones mayores a **USD 100 millones**) "
                "evaluados en Chile entre **1997 y enero de 2024**, con **149.341 fragmentos** de expedientes oficiales indexados."
            )
    with sc2:
        with st.container(border=True, height="stretch"):
            st.markdown("**:material/explore: Límite de alcance y uso en contingencias**")
            st.markdown(
                "No incluye operaciones anteriores a 1997 ni fiscalizaciones posteriores a enero de 2024. "
                "Ante contingencias recientes (como Los Bronces, nov–dic 2026), permite auditar "
                "**alertas previas, riesgos advertidos y compromisos históricos** ya registrados en el expediente."
            )

    st.caption("GLOSARIO REGULATORIO AMBIENTAL")
    gl1, gl2, gl3, gl4 = st.columns(4, gap="small")
    glossary_items = [
        (
            gl1,
            "SEIA",
            "Sistema de Evaluación de Impacto Ambiental",
            "Proceso oficial del Estado de Chile mediante el cual se evalúan los impactos ambientales de grandes proyectos antes de autorizar su ejecución.",
        ),
        (
            gl2,
            "RCA",
            "Resolución de Calificación Ambiental",
            "Permiso ambiental final (aprobatorio o de rechazo) que fija condiciones obligatorias, medidas de mitigación, monitoreos y compromisos exigibles al titular.",
        ),
        (
            gl3,
            "ICE",
            "Informe Consolidado de Evaluación",
            "Informe técnico final del Servicio de Evaluación Ambiental (SEA) que sintetiza las evaluaciones de los organismos públicos y sustenta la recomendación de calificación.",
        ),
        (
            gl4,
            "ICSARA",
            "Solicitud de Aclaraciones, Rectificaciones y/o Ampliaciones",
            "Documento donde las autoridades sectoriales (DGA, SMA, Sernageomin, Seremis, etc.) formulan observaciones técnicas y exigen correcciones al proyecto.",
        ),
    ]
    for col, term, full_name, desc in glossary_items:
        with col.container(border=True, height="stretch"):
            st.badge(term, color="blue")
            st.markdown(f"**{full_name}**")
            st.caption(desc)


# ── Footer nativo ────────────────────────────────────────────────────────────

with st.container(border=True):
    with st.container(
        horizontal=True,
        horizontal_alignment="distribute",
        vertical_alignment="center",
        gap="small",
    ):
        st.caption("STACK DEL PROYECTO RAG")
        st.markdown(
            ":green-badge[SEA API] :blue-badge[OpenAI] :blue-badge[LanceDB] "
            ":gray-badge[GPT-4o mini / 4o] :red-badge[Streamlit] :orange-badge[Hugging Face] :gray-badge[GitHub]",
            width="content",
        )
