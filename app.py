"""Frontend Streamlit V2 para el Agente RAG + BI Determinístico SEIA Chile."""

from __future__ import annotations

import html
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI

APP_DIR = Path(__file__).resolve().parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from core.bi_engine import BIEngine
from core.db_manager import ensure_lancedb_ready
from core.rag_agent_v2 import SEIARAGAgentV2

# ── Configuración de rutas y página ──────────────────────────────────────────

DATA_DIR = APP_DIR / "data"
DB_DIR = DATA_DIR / "lancedb_data"
JSON_PATH = DATA_DIR / "business_intelligence_global.json"
GOLDEN_DOC_PATH = DATA_DIR / "Documento_Dorado_SEIA.md"
MAX_MEMORY_TURNS = 5

st.set_page_config(
    page_title="SEIA RAG V2 — Portafolio Minero",
    page_icon="⛏️",
    layout="wide",
    initial_sidebar_state="collapsed",
)


def _load_api_key() -> str:
    """Carga variables desde .env y st.secrets, validando OPENAI_API_KEY."""
    load_dotenv(dotenv_path=APP_DIR / ".env", override=False)
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key:
        try:
            secret_val = st.secrets.get("OPENAI_API_KEY", "")
            if isinstance(secret_val, str) and secret_val.strip():
                api_key = secret_val.strip()
                os.environ["OPENAI_API_KEY"] = api_key
        except Exception:
            pass
    return api_key


OPENAI_API_KEY = _load_api_key()
if not OPENAI_API_KEY:
    st.error(
        "🔑 **Falta `OPENAI_API_KEY`**. Configura la variable en `.env` o en `.streamlit/secrets.toml` para iniciar la aplicación."
    )
    st.stop()


# ── Inicialización de recursos cacheados ─────────────────────────────────────


@st.cache_resource(show_spinner="Verificando repositorio de expedientes LanceDB...")
def init_lancedb() -> Path:
    return ensure_lancedb_ready(DB_DIR)


@st.cache_resource
def get_openai_client() -> OpenAI:
    return OpenAI()


@st.cache_resource(show_spinner="Cargando motor BI determinístico (91 megaproyectos)...")
def get_bi_engine() -> BIEngine:
    init_lancedb()
    return BIEngine(json_path=JSON_PATH, db_dir=DB_DIR)


@st.cache_resource(show_spinner="Inicializando Swarm Agéntico SEIA V2...")
def get_agent() -> SEIARAGAgentV2:
    init_lancedb()
    return SEIARAGAgentV2(
        db_dir=DB_DIR,
        json_path=JSON_PATH,
        golden_doc_path=GOLDEN_DOC_PATH,
    )


try:
    init_lancedb()
    openai_client = get_openai_client()
    bi_engine = get_bi_engine()
    rag_agent = get_agent()
except Exception as exc:
    st.error(f"Error al inicializar los motores de SEIA RAG V2: {exc}")
    st.stop()


# ── Estilos CSS ──────────────────────────────────────────────────────────────

st.markdown(
    """
    <style>
    .memory-pill {
        display: inline-block;
        background: #eef2ff;
        color: #1e3a8a;
        border: 1px solid #c7d2fe;
        border-radius: 999px;
        padding: 4px 12px;
        font-size: 0.85rem;
        font-weight: 500;
        margin-bottom: 8px;
    }
    .source-card {
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-left: 4px solid #2563eb;
        border-radius: 8px;
        padding: 10px 14px;
        margin-bottom: 8px;
        font-size: 0.88rem;
    }
    .source-title {
        font-weight: 600;
        color: #0f172a;
        margin-bottom: 2px;
    }
    .source-meta {
        color: #475569;
        font-size: 0.82rem;
    }
    .trace-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 10px;
        padding: 12px 16px;
        margin-bottom: 10px;
    }
    .badge {
        display: inline-block;
        padding: 2px 9px;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        margin-right: 6px;
    }
    .badge-ok { background: #dcfce7; color: #166534; }
    .badge-blocked { background: #fee2e2; color: #991b1b; }
    .badge-agent { background: #dbeafe; color: #1e40af; }
    .badge-cat { background: #f1f5f9; color: #334155; }
    .mem-bar-wrap {
        display: flex;
        gap: 6px;
        margin: 6px 0 4px 0;
    }
    .mem-seg {
        flex: 1;
        height: 10px;
        border-radius: 4px;
        background: #e2e8f0;
    }
    .mem-seg.filled-ok { background: #2563eb; }
    .mem-seg.filled-warn { background: #d97706; }
    .mem-seg.filled-lock { background: #dc2626; }
    </style>
    """,
    unsafe_allow_html=True,
)


# ── Estado de sesión ─────────────────────────────────────────────────────────


def _init_session_state() -> None:
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []  # Solo turnos válidos para memoria LLM
    if "display_turns" not in st.session_state:
        st.session_state.display_turns = []  # Turnos completos para UI (incluye bloqueados)
    if "memory_count" not in st.session_state:
        st.session_state.memory_count = 0
    if "last_trace" not in st.session_state:
        st.session_state.last_trace = []


def _reset_conversation() -> None:
    st.session_state.chat_history = []
    st.session_state.display_turns = []
    st.session_state.memory_count = 0
    st.session_state.last_trace = []


_init_session_state()


# ── Helpers de renderizado ───────────────────────────────────────────────────

CURATED_EXAMPLES: List[Tuple[str, str]] = [
    ("Selecciona una pregunta de ejemplo...", ""),
    (
        "🚨 [Alerta · Drenaje ácido] ¿Existían alertas y cargos previos por aguas ácidas y metales pesados?",
        "¿Existían alertas previas, problemas de neutralización y cargos sancionatorios por drenaje ácido, aumento de metales pesados (cobre, hierro, manganeso, aluminio) o falta de entrega de información en el expediente de Los Bronces Integrado?",
    ),
    (
        "🚨 [Alerta · Rebalse y Relaves] ¿Qué riesgos de rebalse y fallas se advirtieron en Pérez Caldera y San Francisco?",
        "¿Qué alertas y análisis de riesgo de rebalse, filtraciones o colapso existían sobre los tranques Pérez Caldera I y II en la cuenca del Estero San Francisco dentro del expediente de Los Bronces Integrado?",
    ),
    (
        "🚨 [Alerta · Neutralización y Deshielos] ¿Qué observaciones hubo sobre la planta de neutralización y balance hídrico?",
        "¿Qué alertas u observaciones técnicas aparecen en el expediente de Los Bronces Integrado sobre la planta de neutralización, estanques acumuladores, piscinas de agua recuperada y el balance de aguas en época de deshielo?",
    ),
    (
        "🚨 [Alerta · Aguas Andinas y Cuenca] ¿Qué impugnó Aguas Andinas sobre hidrología y el riesgo aguas abajo?",
        "¿Qué observaciones e impugnaciones formuló Aguas Andinas sobre hidrología, hidrogeología y posibles afectaciones hacia las subcuencas y bocatomas aguas abajo en el expediente de Los Bronces Integrado?",
    ),
    (
        "🚨 [Alerta · Contingencias y SMA/DGA] ¿Qué falencias de planes de contingencia y alarmas tempranas se advirtieron?",
        "¿Qué alertas, falencias o exigencias sobre planes de contingencia, sistemas de alarma temprana y fiscalización de la SMA y la DGA figuran en el expediente de Los Bronces Integrado?",
    ),
    (
        "🚨 [Análisis Integral · BI + Riesgos] Ficha del proyecto Los Bronces + alertas críticas en San Francisco y glaciares",
        "¿Cuál es la inversión, vida útil, titular y estado de Los Bronces Integrado en el portafolio, y qué alertas críticas aparecen en su expediente sobre el Estero San Francisco y los glaciares?",
    ),
    (
        "📊 [Portafolio] Inversión total y top 5 proyectos",
        "¿Cuál es la inversión total y el top 5 de proyectos con mayor inversión en el portafolio?",
    ),
    (
        "📊 [Portafolio] Concentración regional (Pareto)",
        "¿Qué regiones concentran la mayor cantidad de proyectos e inversión? (Pareto)",
    ),
    (
        "📄 [Expediente] Mitigación hídrica / desalación en Quebrada Blanca Fase 2",
        "¿Qué medidas de mitigación hídrica o desalación contempla Quebrada Blanca Fase 2 en su RCA?",
    ),
    (
        "🧩 [BI + Expediente] Consulta indígena y focos críticos en Antofagasta",
        "¿Cuántos proyectos requieren consulta indígena en Antofagasta y qué focos ambientales críticos presentan sus expedientes?",
    ),
]

LOS_BRONCES_QA_ALERTS: List[Dict[str, str]] = [
    {
        "id": "qa_lb_1",
        "badge": "🔴 Riesgo Hídrico / Drenaje Ácido",
        "question": (
            "¿Existían alertas previas, problemas de neutralización y cargos sancionatorios por "
            "drenaje ácido, aumento de metales pesados (cobre, hierro, manganeso, aluminio) o "
            "falta de entrega de información en el expediente de Los Bronces Integrado?"
        ),
        "answer": (
            "Sí. El expediente registra problemas documentados de drenaje ácido desde **2005** y un "
            "procedimiento sancionatorio iniciado el **30 de septiembre de 2010** con cargos por: "
            "(a) no evaluar detalladamente las causas del drenaje ácido, (b) incumplir la RCA al no "
            "conducir aguas ácidas a instalaciones industriales y (c) **no entregar información solicitada "
            "por la autoridad (CONAMA)**. Además, se descartó que añadir hidróxido de sodio (NaOH) para "
            "ajustar el pH a ~5 tratara el 100% de las aguas, y el **Ordinario N° 1394** consignó aumentos "
            "de **aluminio, cobre total, hierro total, manganeso total, sulfatos y conductividad** desde "
            "2006 en el Depósito de Estériles Donoso."
        ),
        "source": "Anexo Participación Ciudadana — Los Bronces Integrado (Partes 22–24)",
    },
    {
        "id": "qa_lb_2",
        "badge": "🔴 Riesgo de Rebalse / Tranques de Relaves",
        "question": (
            "¿Qué alertas y análisis de riesgo de rebalse, filtraciones o colapso existían sobre los "
            "tranques Pérez Caldera I y II en la cuenca del Estero San Francisco dentro del expediente "
            "de Los Bronces Integrado?"
        ),
        "answer": (
            "El expediente advierte el antecedente crítico del **14 de diciembre de 1987**, cuando fuertes "
            "lluvias dejaron a los tranques **Pérez Caldera I y II** *\"a 50 cm de la cota superior\"* en la "
            "cuenca del Río/Estero San Francisco, aguas arriba de **El Arrayán**. También señala el vencimiento "
            "en 2015 del plazo de 25 años para retirar relaves (y una prórroga por avenimiento de 1989 "
            "cuestionada en PAC), alertando riesgos de **infiltración a napas y derrame/vertido por rotura o "
            "rebalse** y exigiendo un estudio independiente de estabilidad ante **rebalse por inundación**, "
            "sistema de **alarma temprana** y protocolos de evacuación."
        ),
        "source": "Anexo Participación Ciudadana — Los Bronces Integrado (Partes 40–41, 43, 53)",
    },
    {
        "id": "qa_lb_3",
        "badge": "🟠 Riesgo Operacional / Planta de Neutralización y Deshielos",
        "question": (
            "¿Qué alertas u observaciones técnicas aparecen en el expediente de Los Bronces Integrado "
            "sobre la planta de neutralización, estanques acumuladores, piscinas de agua recuperada y "
            "el balance de aguas en época de deshielo?"
        ),
        "answer": (
            "Se plantearon observaciones técnicas exigiendo transparencia y detalle sobre la capacidad y "
            "operación de los **estanques acumuladores de la Planta de Neutralización**, el **estanque piscina "
            "de agua recuperada** y el **balance de aguas** completo (ingresos y egresos tanto a nivel de proceso "
            "de Los Bronces como de la **cuenca del Estero San Francisco**), incluyendo el manejo de flujos en "
            "**época de deshielo** en alta cordillera."
        ),
        "source": "Anexo Participación Ciudadana — Los Bronces Integrado (Partes 63, 489, 1154)",
    },
    {
        "id": "qa_lb_4",
        "badge": "🟠 Riesgo Sanitario / Impugnación de Aguas Andinas y Aguas Abajo",
        "question": (
            "¿Qué observaciones e impugnaciones formuló Aguas Andinas sobre hidrología, hidrogeología y "
            "posibles afectaciones hacia las subcuencas y bocatomas aguas abajo en el expediente de "
            "Los Bronces Integrado?"
        ),
        "answer": (
            "El expediente consigna que la concesionaria **Aguas Andinas** formuló observaciones al EIA "
            "**impugnando el estudio de hidrología e hidrogeología por insuficiente**, advirtiendo que el área "
            "de influencia omitía la subsubcuenca completa y que *\"una posible afectación en la parte alta "
            "afectaría la totalidad de la subcuenca\"*. Adicionalmente, observaciones de PAC alertaron impactos "
            "sobre caudales (~23 L/s / 1,987,200 L/día vinculados al Túnel Los Sulfatos) que alimentaban pozos "
            "y **bocatomas aguas abajo en El Arrayán**."
        ),
        "source": "Anexo Participación Ciudadana — Los Bronces Integrado (Partes 105, 152)",
    },
    {
        "id": "qa_lb_5",
        "badge": "🔵 Ficha BI + Riesgo Ambiental en Cuenca y Glaciares",
        "question": (
            "¿Cuál es la inversión, vida útil, titular y estado de Los Bronces Integrado en el portafolio, "
            "y qué alertas críticas aparecen en su expediente sobre el Estero San Francisco y los glaciares?"
        ),
        "answer": (
            "En el portafolio estructurado, **Los Bronces Integrado** (*Anglo American Sur S.A.*) figura como "
            "proyecto **Aprobado** (`Interregional`, RCA N° 1036), inversión de **US$ 3,000 MM**, vida útil de "
            "**14 años**, tasa de **180,000 tpd** y sin Consulta Indígena. En su expediente se concentran "
            "advertencias críticas sobre impactos hidrológicos/hidrogeológicos en la cuenca del **Estero San "
            "Francisco**, intervenciones superficiales y sedimentación de material particulado sobre **glaciares** "
            "(ej. Glaciar La Paloma / Infiernillo) y solicitud de estudios independientes de balance hídrico."
        ),
        "source": "BI Determinístico (91 proyectos) + Anexo Participación Ciudadana (Partes 109, 162, 413)",
    },
]


def _render_memory_meter(used: int, cap: int = MAX_MEMORY_TURNS) -> None:
    """Renderiza el contador visual segmentado de 5 barras."""
    remaining = max(0, cap - used)
    if used >= cap:
        fill_cls = "filled-lock"
    elif remaining == 1:
        fill_cls = "filled-warn"
    else:
        fill_cls = "filled-ok"

    segments_html = "".join(
        f'<div class="mem-seg {fill_cls if idx < used else ""}"></div>'
        for idx in range(cap)
    )
    st.markdown(
        f"""
        <div>
            <div style="display:flex; justify-content:space-between; font-size:0.86rem; font-weight:600; color:#334155;">
                <span>🧠 Memoria de conversación</span>
                <span>{used}/{cap} preguntas</span>
            </div>
            <div class="mem-bar-wrap">{segments_html}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if used >= cap:
        st.error(
            "🔒 Límite de memoria alcanzado (5/5). Haz clic en **🔄 Nueva conversación** para continuar."
        )
    elif remaining == 1:
        st.warning("⚠️ Te queda **1/5** pregunta disponible en esta conversación.")


def _query_baseline_no_rag(user_query: str) -> str:
    """Consulta directa al LLM sin contexto RAG para comparativa."""
    try:
        resp = openai_client.chat.completions.create(
            model="gpt-4o-mini",
            temperature=0.2,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Eres un asistente general. Responde en español de forma concisa "
                        "según tu conocimiento general sin acceso a documentos ni bases de datos."
                    ),
                },
                {"role": "user", "content": user_query},
            ],
        )
        return (resp.choices[0].message.content or "").strip()
    except Exception as exc:
        return f"Error al consultar modelo base sin RAG: {exc}"


def _render_chart_data(chart_data: List[Dict[str, Any]], key_suffix: str) -> None:
    """Renderiza chart_data de BIEngine usando st.bar_chart con etiquetas limpias."""
    if not chart_data:
        return
    rows = []
    for item in chart_data:
        label = str(item.get("label", "Sin etiqueta"))
        value = item.get("value", 0.0)
        rows.append({"Categoría": label, "Valor": float(value) if value is not None else 0.0})
    chart_df = pd.DataFrame(rows)
    if not chart_df.empty:
        st.caption("📊 Gráfico determinístico (BIEngine)")
        st.bar_chart(chart_df.set_index("Categoría")["Valor"], use_container_width=True)


def _render_sources(sources: List[Dict[str, Any]]) -> None:
    """Renderiza tarjetas HTML escapadas para las fuentes recuperadas."""
    if not sources:
        return
    with st.expander(f"📄 Fuentes recuperadas ({len(sources)})", expanded=False):
        for src in sources:
            doc = html.escape(str(src.get("doc", "Expediente")))
            proyecto = html.escape(str(src.get("proyecto", "Titular")))
            seccion = html.escape(str(src.get("seccion", "")))
            score = html.escape(str(src.get("score", "")))
            st.markdown(
                f"""
                <div class="source-card">
                    <div class="source-title">{doc}</div>
                    <div class="source-meta">Titular: {proyecto} · {seccion} · Relevancia: {score}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def _render_traceability(steps: List[Dict[str, Any]]) -> None:
    """Renderiza la trazabilidad detallada del Swarm V2."""
    st.markdown("### 🛰️ Trazabilidad del Swarm V2")
    if not steps:
        st.info("Envía una consulta en el chat para inspeccionar los pasos ejecutados por el Swarm V2.")
        return

    for idx, step in enumerate(steps, start=1):
        agent_name = html.escape(str(step.get("agent", "Agente")))
        category = html.escape(str(step.get("category", "N/A")))
        filter_used = step.get("filter_used")
        filter_text = html.escape(str(filter_used)) if filter_used else "Sin pre-filtro"
        time_sec = step.get("time_seconds", 0.0)
        is_blocked = bool(step.get("blocked", False))
        sub_q = html.escape(str(step.get("query", "")))

        status_badge = (
            '<span class="badge badge-blocked">🛡️ BLOQUEADO</span>'
            if is_blocked
            else '<span class="badge badge-ok">✅ PERMITIDO</span>'
        )

        st.markdown(
            f"""
            <div class="trace-card">
                <div style="margin-bottom:6px;">
                    <strong>Paso {idx}</strong> &nbsp;
                    {status_badge}
                    <span class="badge badge-agent">{agent_name}</span>
                    <span class="badge badge-cat">Categoría: {category}</span>
                    <span class="badge badge-cat">⏱️ {time_sec:.3f} s</span>
                </div>
                <div style="font-size:0.86rem; color:#334155;">
                    <strong>Sub-consulta:</strong> {sub_q}<br/>
                    <strong>Pre-filtro LanceDB:</strong> <code>{filter_text}</code>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def _process_user_query(user_query: str, compare_no_rag: bool) -> None:
    """Ejecuta la consulta contra SEIARAGAgentV2 (y opcionalmente baseline sin RAG)."""
    q_clean = user_query.strip()
    if not q_clean:
        return

    with st.spinner("Ejecutando Swarm Agéntico V2..."):
        rag_answer, steps = rag_agent.query(
            user_query=q_clean,
            chat_history=st.session_state.chat_history,
        )

    is_blocked = any(bool(s.get("blocked", False)) for s in steps)

    no_rag_answer: Optional[str] = None
    if compare_no_rag:
        if is_blocked:
            no_rag_answer = "🛡️ Consulta bloqueada por políticas de seguridad/ámbito antes de invocar al modelo base."
        else:
            with st.spinner("Consultando modelo base SIN RAG para comparativa..."):
                no_rag_answer = _query_baseline_no_rag(q_clean)

    # Extraer rewritten_query, chart_data y sources desde los pasos
    rewritten_query = ""
    all_charts: List[Dict[str, Any]] = []
    all_sources: List[Dict[str, Any]] = []
    for s in steps:
        if not rewritten_query and s.get("rewritten_query"):
            rewritten_query = str(s["rewritten_query"])
        if s.get("category") == "bi_determinista" and s.get("chart_data"):
            all_charts.extend(s["chart_data"])
        elif s.get("chart_data"):
            all_charts.extend(s["chart_data"])
        if s.get("sources"):
            all_sources.extend(s["sources"])

    memory_applied = (
        not is_blocked
        and bool(st.session_state.chat_history)
        and bool(rewritten_query)
    )

    if not is_blocked:
        st.session_state.chat_history.append({"role": "user", "content": q_clean})
        st.session_state.chat_history.append({"role": "assistant", "content": rag_answer})
        st.session_state.memory_count += 1

    st.session_state.display_turns.append(
        {
            "user_query": q_clean,
            "rewritten_query": rewritten_query,
            "memory_applied": memory_applied,
            "rag_answer": rag_answer,
            "no_rag_answer": no_rag_answer,
            "compare_no_rag": compare_no_rag,
            "chart_data": all_charts,
            "sources": all_sources,
            "steps": steps,
            "blocked": is_blocked,
        }
    )
    st.session_state.last_trace = steps


# ── Encabezado principal ─────────────────────────────────────────────────────

st.title("⛏️ SEIA RAG V2 — Inteligencia del Portafolio Minero Chile")
st.caption(
    "Arquitectura híbrida: BI Determinístico en Pandas (91 megaproyectos) + Búsqueda Vectorial pre-filtrada + Reporte Global + Verificador Anti-Alucinación."
)

tab_chat, tab_bi, tab_audit = st.tabs(
    [
        "💬 Chat Agéntico V2",
        "📊 Explorador BI (91 Megaproyectos)",
        "🔍 Auditoría V1 vs V2",
    ]
)


# ── TAB 1: Chat Agéntico V2 ──────────────────────────────────────────────────

with tab_chat:
    ctrl_col1, ctrl_col2, ctrl_col3 = st.columns([2.2, 1.3, 1.0])
    with ctrl_col1:
        _render_memory_meter(st.session_state.memory_count, MAX_MEMORY_TURNS)
    with ctrl_col2:
        show_no_rag = st.toggle(
            "Mostrar comparativa SIN RAG",
            value=True,
            help="Compara la respuesta del LLM sin contexto frente al Swarm V2.",
        )
    with ctrl_col3:
        st.write("")
        if st.button("🔄 Nueva conversación", use_container_width=True):
            _reset_conversation()
            st.rerun()

    st.divider()

    is_locked = st.session_state.memory_count >= MAX_MEMORY_TURNS

    example_labels = [label for label, _ in CURATED_EXAMPLES]
    example_map = dict(CURATED_EXAMPLES)

    ex_col1, ex_col2 = st.columns([4, 1])
    with ex_col1:
        selected_example_label = st.selectbox(
            "Preguntas de ejemplo curadas",
            options=example_labels,
            index=0,
            disabled=is_locked,
        )
    selected_example_query = example_map.get(selected_example_label, "")
    with ex_col2:
        st.write("")
        st.write("")
        run_example = st.button(
            "⚡ Consultar ejemplo",
            use_container_width=True,
            disabled=is_locked or not selected_example_query,
        )

    with st.expander(
        "🚨 Alertas Previas Detectadas — Contingencia Los Bronces (Preguntas y Respuestas)",
        expanded=False,
    ):
        st.markdown(
            """
            **Contexto actual (Nov–Dic 2026):** Tras una falla eléctrica en alta cordillera (25 nov 2026) asociada a nieve/deshielos que detuvo bombas de solución ácida (**PLS**), se produjeron rebalses y descargas hacia el **Estero San Francisco / Río Mapocho** (incluyendo planta de neutralización y alertas en **tranque Pérez Caldera**), suspensiones preventivas de **Aguas Andinas**, alerta sanitaria en la RM, **3 cargos de la SMA**, clausura de **Sernageomin**, paralización judicial hasta el **15 ene 2027** y querellas criminales.

            > **Alcance temporal:** Los expedientes indexados cubren el **histórico del SEIA hasta enero de 2024** (`Los Bronces Integrado`, *Anglo American Sur S.A.*, **RCA N° 1036**, **1,489 fragmentos**). No incluyen fiscalizaciones de nov–dic 2026, pero muestran **alertas tempranas y riesgos previos documentados**:
            """
        )
        for item in LOS_BRONCES_QA_ALERTS:
            with st.container(border=True):
                st.markdown(f"**{item['badge']}**")
                st.markdown(f"**Pregunta:** {item['question']}")
                st.markdown(f"**Respuesta:** {item['answer']}")
                q_col, b_col = st.columns([3.5, 1.5])
                with q_col:
                    st.caption(f"📄 Fuente: {item['source']}")
                with b_col:
                    if st.button(
                        "⚡ Probar en vivo en el Chat",
                        key=f"try_{item['id']}",
                        use_container_width=True,
                        disabled=is_locked,
                    ):
                        _process_user_query(item["question"], show_no_rag)
                        st.rerun()

    with st.form("chat_v2_form", clear_on_submit=True):
        inp_col1, inp_col2 = st.columns([5, 1])
        with inp_col1:
            user_text = st.text_input(
                "Escribe tu consulta sobre el portafolio minero SEIA:",
                placeholder="Ej: ¿Qué antecedentes de drenaje ácido o contingencia existen en Los Bronces Integrado?",
                disabled=is_locked,
                label_visibility="collapsed",
            )
        with inp_col2:
            submitted = st.form_submit_button(
                "Enviar",
                type="primary",
                use_container_width=True,
                disabled=is_locked,
            )

    if run_example and not is_locked and selected_example_query:
        _process_user_query(selected_example_query, show_no_rag)
        st.rerun()

    if submitted and not is_locked and user_text.strip():
        _process_user_query(user_text, show_no_rag)
        st.rerun()

    # Historial de turnos
    for turn_idx, turn in enumerate(st.session_state.display_turns):
        with st.chat_message("user"):
            st.markdown(turn["user_query"])
            if turn.get("memory_applied") and turn.get("rewritten_query"):
                safe_rewritten = html.escape(turn["rewritten_query"])
                st.markdown(
                    f'<div class="memory-pill">🧠 Memoria aplicada → {safe_rewritten}</div>',
                    unsafe_allow_html=True,
                )

        with st.chat_message("assistant"):
            if turn.get("compare_no_rag") and turn.get("no_rag_answer") is not None:
                col_no_rag, col_rag = st.columns(2)
                with col_no_rag:
                    st.markdown("#### 🤖 SIN RAG (LLM Base)")
                    st.markdown(turn["no_rag_answer"])
                with col_rag:
                    st.markdown("#### 🧠 CON RAG V2 (Swarm + BI)")
                    st.markdown(turn["rag_answer"])
                    _render_chart_data(turn.get("chart_data", []), f"turn_{turn_idx}")
                    _render_sources(turn.get("sources", []))
            else:
                st.markdown("#### 🧠 CON RAG V2 (Swarm + BI)")
                st.markdown(turn["rag_answer"])
                _render_chart_data(turn.get("chart_data", []), f"turn_{turn_idx}")
                _render_sources(turn.get("sources", []))

    st.divider()
    _render_traceability(st.session_state.last_trace)


# ── TAB 2: Explorador BI (91 Megaproyectos) ──────────────────────────────────

with tab_bi:
    st.subheader("📊 Explorador BI Determinístico — 91 Megaproyectos SEIA")
    st.caption("Cálculos instantáneos sobre Pandas (`BIEngine`), con cero costo de LLM.")

    df_all = bi_engine.df.copy()

    f_col1, f_col2, f_col3, f_col4 = st.columns(4)
    with f_col1:
        regions_opts = sorted(df_all["region"].dropna().unique().tolist())
        sel_regions = st.multiselect("Región", options=regions_opts, default=[])
    with f_col2:
        estados_opts = sorted(df_all["estado_aprobacion"].dropna().unique().tolist())
        sel_estados = st.multiselect("Estado de aprobación", options=estados_opts, default=[])
    with f_col3:
        tipos_opts = sorted(df_all["tipo_proyecto"].dropna().unique().tolist())
        sel_tipos = st.multiselect("Tipo de proyecto", options=tipos_opts, default=[])
    with f_col4:
        sel_ci = st.selectbox(
            "Consulta Indígena",
            options=["Todas", "Sí", "No", "No especificado"],
            index=0,
        )

    filtered_df = df_all.copy()
    if sel_regions:
        filtered_df = filtered_df[filtered_df["region"].isin(sel_regions)]
    if sel_estados:
        filtered_df = filtered_df[filtered_df["estado_aprobacion"].isin(sel_estados)]
    if sel_tipos:
        filtered_df = filtered_df[filtered_df["tipo_proyecto"].isin(sel_tipos)]
    if sel_ci == "Sí":
        filtered_df = filtered_df[filtered_df["requiere_consulta_indigena"] == True]  # noqa: E712
    elif sel_ci == "No":
        filtered_df = filtered_df[filtered_df["requiere_consulta_indigena"] == False]  # noqa: E712
    elif sel_ci == "No especificado":
        filtered_df = filtered_df[filtered_df["requiere_consulta_indigena"].isna()]

    # KPIs
    inv_series = filtered_df["inversion_mm_usd"].dropna()
    vida_series = filtered_df["vida_util_anos"].dropna()
    ci_yes = int((filtered_df["requiere_consulta_indigena"] == True).sum())  # noqa: E712

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Proyectos coincidentes", f"{len(filtered_df)} / {len(df_all)}")
    k2.metric("Inversión total", f"US$ {inv_series.sum():,.1f} MM")
    k3.metric(
        "Inversión promedio",
        f"US$ {inv_series.mean():,.1f} MM" if len(inv_series) else "—",
    )
    k4.metric(
        "Vida útil promedio / Consulta Indígena",
        f"{vida_series.mean():.1f} años" if len(vida_series) else "—",
        delta=f"{ci_yes} con Consulta Indígena",
    )

    st.divider()

    # Gráficos
    ch1, ch2, ch3 = st.columns(3)
    with ch1:
        st.markdown("**Inversión por Región (MM USD)**")
        if not filtered_df.empty:
            reg_inv = (
                filtered_df.groupby("region")["inversion_mm_usd"]
                .sum()
                .fillna(0)
                .sort_values(ascending=False)
            )
            st.bar_chart(reg_inv, use_container_width=True)
        else:
            st.info("Sin datos.")

    with ch2:
        st.markdown("**Proyectos por Mineral Principal**")
        if not filtered_df.empty:
            min_df = filtered_df.explode("minerales_principales")
            min_df = min_df[min_df["minerales_principales"].notna() & (min_df["minerales_principales"] != "")]
            if not min_df.empty:
                min_counts = min_df["minerales_principales"].value_counts().head(10)
                st.bar_chart(min_counts, use_container_width=True)
            else:
                st.info("Sin minerales especificados.")
        else:
            st.info("Sin datos.")

    with ch3:
        st.markdown("**Proyectos por Estado de Aprobación**")
        if not filtered_df.empty:
            est_counts = filtered_df["estado_aprobacion"].value_counts()
            st.bar_chart(est_counts, use_container_width=True)
        else:
            st.info("Sin datos.")

    st.divider()
    st.markdown("**Listado de Proyectos Coincidentes**")

    display_df = filtered_df[
        [
            "proyecto",
            "titular_empresa",
            "region",
            "tipo_proyecto",
            "estado_aprobacion",
            "inversion_mm_usd",
            "vida_util_anos",
            "tasa_procesamiento_tpd",
            "requiere_consulta_indigena",
            "minerales_principales",
        ]
    ].copy()
    display_df["minerales_principales"] = display_df["minerales_principales"].apply(
        lambda lst: ", ".join(str(x) for x in lst) if isinstance(lst, list) and lst else "—"
    )
    display_df["requiere_consulta_indigena"] = display_df["requiere_consulta_indigena"].apply(
        lambda v: "Sí" if v is True else ("No" if v is False else "No especificado")
    )
    display_df.columns = [
        "Proyecto",
        "Titular",
        "Región",
        "Tipo",
        "Estado",
        "Inversión (MM USD)",
        "Vida Útil (años)",
        "Tasa (tpd)",
        "Consulta Indígena",
        "Minerales",
    ]
    st.dataframe(
        display_df.sort_values(by="Inversión (MM USD)", ascending=False, na_position="last"),
        use_container_width=True,
        hide_index=True,
    )


# ── TAB 3: Auditoría V1 vs V2 ────────────────────────────────────────────────

with tab_audit:
    st.subheader("🔍 Auditoría de Arquitectura: SEIA RAG V1 vs V2")
    st.markdown(
        "Resumen de las mejoras estructurales incorporadas en **V2** para eliminar alucinaciones cuantitativas, "
        "mejorar la precisión documental y entregar trazabilidad completa."
    )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Proyectos en BI Determinista", "91", delta="100% Pandas")
    m2.metric("Motores de Enrutamiento", "3", delta="BI + Vector + Global")
    m3.metric("Cap de Memoria", "5 turnos", delta="Reescritura standalone")
    m4.metric("Verificación Final", "Activa", delta="Anti-alucinación")

    st.markdown("### Mejoras Clave de V2")
    st.markdown(
        """
        - **BI Determinístico sobre 91 proyectos vs Markdown:** En V1 las sumas, promedios y rankings dependían de interpretación de texto en Markdown; en V2 `BIEngine` calcula todas las métricas en Pandas con exactitud matemática y genera `chart_data` listo para graficar.
        - **Pre-filtrado en LanceDB (`.where()`) + Fallback:** En V1 la búsqueda vectorial era siempre global; en V2 `_extract_lancedb_filter` extrae `proyecto`, `region` y `estado` validados contra el catálogo real y aplica `.where(...)`, con fallback automático sin filtro si hay menos de 3 resultados.
        - **Verificador Anti-Alucinación (`_verify_and_polish`):** Contrasta cifras y nombres de proyectos del borrador contra la evidencia recuperada y limpia cualquier jerga interna.
        - **Guardrails Dinámicos:** Inyecta los 91 nombres reales de proyectos para evitar falsos bloqueos y combina reglas regex de *prompt injection* con clasificación semántica.
        - **Memoria de 5 preguntas:** Reescribe preguntas de seguimiento a consultas autocontenidas (`🧠 Memoria aplicada → ...`); las consultas bloqueadas no consumen cupo.
        """
    )

    st.markdown("### Comparativa Arquitectónica")
    comparison_rows = [
        {
            "Dimensión": "Motor Cuantitativo / BI",
            "V1 (Baseline)": "Lectura de Markdown por LLM (propenso a errores aritméticos)",
            "V2 (Actual)": "BIEngine determinístico en Pandas sobre 91 proyectos + OpenAI Tool Calling",
        },
        {
            "Dimensión": "Búsqueda Vectorial",
            "V1 (Baseline)": "Búsqueda global sin filtros de metadatos",
            "V2 (Actual)": "Pre-filtrado LanceDB (.where por proyecto/región/estado) + fallback + RankGPT",
        },
        {
            "Dimensión": "Verificación de Respuesta",
            "V1 (Baseline)": "Sin etapa de verificación posterior",
            "V2 (Actual)": "Crítico/Verificador (_verify_and_polish) contra evidencia + limpieza de jerga",
        },
        {
            "Dimensión": "Guardrails",
            "V1 (Baseline)": "Reglas estáticas generales",
            "V2 (Actual)": "Guardrail dinámico con catálogo real de 91 proyectos + detección prompt injection",
        },
        {
            "Dimensión": "Memoria Conversacional",
            "V1 (Baseline)": "Sin control estricto de cupo ni reescritura explícita",
            "V2 (Actual)": "Tope de 5 preguntas válidas (bloqueos no consumen) + reescritura standalone",
        },
        {
            "Dimensión": "Visualización y Trazabilidad",
            "V1 (Baseline)": "Solo texto y fuentes básicas",
            "V2 (Actual)": "Gráficos determinísticos (chart_data), comparativa SIN RAG y trazabilidad del Swarm",
        },
    ]
    st.dataframe(pd.DataFrame(comparison_rows), use_container_width=True, hide_index=True)
