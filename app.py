import html
import os
import re
import sys
import textwrap
from pathlib import Path
from typing import Any, Dict, List, Optional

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
AGENT_VERSION = "v2-hybrid-citations"

st.set_page_config(
    page_title="RAG Agéntico — Análisis de Documentos Ambientales (Minería Chile)",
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


def format_chat_html(text: str) -> str:
    """Escapa HTML de forma segura y preserva negritas Markdown y saltos de línea."""
    escaped = html.escape(str(text or ""))
    escaped = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", escaped)
    return escaped.replace("\n", "<br>")


# ── Preguntas por Perfil (SOLO preguntas, ejecutadas en vivo) ────────────────

personas: List[Dict[str, Any]] = [
    {
        "nombre": "Contingencia Los Bronces",
        "emoji": "🚨",
        "role": "Auditoría de alertas previas",
        "preguntas": [
            {
                "q": "¿Existían alertas previas, problemas de neutralización y cargos sancionatorios por drenaje ácido, aumento de metales pesados (cobre, hierro, manganeso, aluminio) o falta de entrega de información en el expediente de Los Bronces Integrado?",
                "type": "🔍 Expediente",
            },
            {
                "q": "¿Qué alertas y análisis de riesgo de rebalse, filtraciones o colapso existían sobre los tranques Pérez Caldera I y II en la cuenca del Estero San Francisco dentro del expediente de Los Bronces Integrado?",
                "type": "🔍 Expediente",
            },
            {
                "q": "¿Qué alertas u observaciones técnicas aparecen en el expediente de Los Bronces Integrado sobre la planta de neutralización, estanques acumuladores, piscinas de agua recuperada y el balance de aguas en época de deshielo?",
                "type": "🔍 Expediente",
            },
            {
                "q": "¿Qué observaciones e impugnaciones formuló Aguas Andinas sobre hidrología, hidrogeología y posibles afectaciones hacia las subcuencas y bocatomas aguas abajo en el expediente de Los Bronces Integrado?",
                "type": "🔍 Expediente",
            },
            {
                "q": "¿Qué alertas, falencias o exigencias sobre planes de contingencia, sistemas de alarma temprana y fiscalización de la SMA y la DGA figuran en el expediente de Los Bronces Integrado?",
                "type": "🔍 Expediente",
            },
        ],
    },
    {
        "nombre": "Consultora EIA",
        "emoji": "📊",
        "role": "Ingeniería ambiental",
        "preguntas": [
            {"q": "¿Qué planes de cierre y vida útil estimada se definieron para el proyecto El Espino?", "type": "🔍 Específica"},
            {"q": "¿Cuáles son los compromisos y exigencias de monitoreo de calidad del agua para el proyecto Santo Domingo?", "type": "🔍 Específica"},
            {"q": "¿Qué variables metodológicas se utilizaron para medir el ruido en la fase de construcción de Blanco y Negro?", "type": "🔍 Específica"},
            {"q": "¿Qué planes de monitoreo de fauna silvestre (especialmente aves) tiene el proyecto El Espino?", "type": "🔍 Específica"},
            {"q": "¿Cuáles son los principales motivos de rechazo ambiental identificados en el portafolio minero del SEIA?", "type": "📊 Global"},
        ],
    },
    {
        "nombre": "Empresa minera",
        "emoji": "⛏️",
        "role": "Factibilidad",
        "preguntas": [
            {"q": "¿Cómo se justificó la no afectación de glaciares en la evaluación de Los Bronces Integrado?", "type": "🔍 Específica"},
            {"q": "¿Cuáles son los compromisos voluntarios asociados al monitoreo participativo en Salares Norte?", "type": "🔍 Específica"},
            {"q": "¿Cuáles son los proyectos mineros con mayor inversión aprobados en la Región de Atacama?", "type": "📊 Global"},
            {"q": "¿Cuánto es la inversión total del portafolio y qué proyectos contemplan una planta desaladora?", "type": "🧩 Compuesta"},
            {"q": "¿Qué proyectos de explotación de cobre lideran la inversión en la Región de Antofagasta?", "type": "🧩 Compuesta"},
        ],
    },
    {
        "nombre": "Abogada ambiental",
        "emoji": "⚖️",
        "role": "Litigación",
        "preguntas": [
            {"q": "¿Cuáles fueron los fundamentos jurídicos del SEA para rechazar el proyecto Fénix Gold?", "type": "🔍 Específica"},
            {"q": "¿Qué fallas procedimentales se reclamaron con mayor frecuencia en la reclamación de Dominga?", "type": "🔍 Específica"},
            {"q": "¿Qué proyectos del portafolio fueron calificados como Rechazados o Desistidos y bajo qué argumentos?", "type": "📊 Global"},
            {"q": "¿Qué proporción de proyectos del portafolio requirieron Consulta Indígena (Convenio 169)?", "type": "📊 Global"},
            {"q": "¿Qué comunas registran mayor concentración de proyectos y cuáles son sus titulares?", "type": "📊 Global"},
        ],
    },
    {
        "nombre": "ONG / comunidad",
        "emoji": "🌱",
        "role": "Incidencia",
        "preguntas": [
            {"q": "¿Cómo afecta la extracción hídrica a las comunidades del Salar de Atacama en los proyectos aprobados?", "type": "🔍 Específica"},
            {"q": "¿Qué proyectos del portafolio han tenido exigencias de Consulta Indígena en la Región de Antofagasta?", "type": "🧩 Compuesta"},
            {"q": "¿Cuánto es la inversión de Santo Domingo y cuáles son sus compromisos de monitoreo de agua de mar?", "type": "🧩 Compuesta"},
        ],
    },
]

# ── Datos de Evaluación (Pestaña 2: Evaluación) ──────────────────────────────

eval_tests = [
    {
        "q": "¿Qué medidas de mitigación se exigen en proyectos mineros en zonas de glaciares?",
        "cat": "direct_fact",
        "mrr": 0.92, "ndcg": 0.88, "cov": "6/7", "cov_pct": 86,
        "acc": 4.5, "com": 4.0, "rel": 4.5,
        "generated": "En el contexto del proyecto 'Los Bronces Integrado' de Anglo American Sur S.A. (y otros expedientes), se destacan medidas de mitigación exigidas como: 1) Prohibición de alterar irreversiblemente los glaciares mediante intervenciones físicas directas; 2) Establecimiento de un buffer o permisos ambientales sectoriales administrados por la DGA para mejorar la fiscalización; 3) Modelación de la calidad del aire y el impacto de la sedimentación de material particulado sobre la superficie del glaciar; 4) Incorporación de estudios de ablación e impactos futuros del cambio climático sobre los glaciares en el área de influencia.",
        "reference": "De acuerdo con proyectos como Los Bronces Integrado, el estándar exigido es la 'No afectación de glaciares' (cero intervención física directa), complementado con estudios de depósito de material particulado (polvo), modelación de calidad del aire y planes de monitoreo hidrogeológico/glaciológico.",
        "feedback": "La respuesta generada recupera correctamente los detalles reales indexados en el expediente, citando el estándar de 'No afectación de glaciares' y la modelación de material particulado/calidad del aire para evitar impactos indirectos.",
    },
    {
        "q": "¿Cuáles son los motivos más frecuentes de rechazo de EIAs en Chile?",
        "cat": "conditional",
        "mrr": 1.00, "ndcg": 0.95, "cov": "5/6", "cov_pct": 90,
        "acc": 4.5, "com": 4.0, "rel": 4.5,
        "generated": "De acuerdo con el Reporte Consolidado del Portafolio del SEIA, tres proyectos han sido rechazados formalmente en el registro de expedientes mineros. Los motivos de rechazo ambiental generales y focos de observaciones críticas comunes se centran en: 1) Afectación de Fauna Protegida (46 menciones de observaciones/ICSARAs); 2) Impacto y escasez de Recursos Hídricos y Acuíferos (32 menciones); 3) Alteraciones de la Calidad del Aire (Polvo y MP con 26 menciones); 4) Afectación de Flora y Bofedales (7 menciones); y 5) Impactos insuficientemente evaluados sobre comunidades indígenas / medio humano (6 menciones).",
        "reference": "Rechazo por línea de base incompleta (especialmente hídrica y glaciológica), impactos insuficientemente evaluados sobre pueblos originarios, fragmentación del proyecto, y en algunos casos oposición ciudadana con argumentos técnicos fundados.",
        "feedback": "Al activar el Reporte Consolidado del Portafolio, el sistema identifica los focos de conflicto críticos reales consolidados (fauna, recursos hídricos, calidad del aire y comunidades).",
    },
    {
        "q": "¿Qué condiciones de monitoreo de calidad del agua se exigen en EIAs mineras?",
        "cat": "temporal",
        "mrr": 0.85, "ndcg": 0.82, "cov": "5/5", "cov_pct": 100,
        "acc": 4.5, "com": 4.0, "rel": 4.5,
        "generated": "Las condiciones de monitoreo hídrico exigidas en los EIAs incluyen: 1) Mediciones mensuales de parámetros fisicoquímicos y metales pesados (molibdeno, arsénico, sulfatos, manganeso, conductividad) en pozos de monitoreo durante la operación y hasta 10 años post-cierre (como en RT Sulfuros); 2) Datos críticos aguas abajo de sistemas de inyección (Quebrada Blanca Fase 2); y 3) Planes de alerta y reporte inmediato a la DGA ante variaciones semanales en pozos cercanos a pilas de lixiviación (Tres Valles).",
        "reference": "El monitoreo debe ser mensual o trimestral según la categoría del proyecto, incluye parámetros fisicoquímicos y metales pesados (As, Pb, Hg), con reportes semestrales al SEA y planes de respuesta ante exceedances. En proyectos con tranques de relaves el estándar es mensual.",
        "feedback": "Recupera información de múltiples expedientes reales (RT Sulfuros, Tres Valles, Quebrada Blanca) con frecuencias exactas, parámetros específicos y plazos de post-cierre detallados.",
    },
    {
        "q": "¿Qué compromisos ambientales voluntarios aparecen con más frecuencia en RCAs mineras?",
        "cat": "comparative",
        "mrr": 0.90, "ndcg": 0.85, "cov": "5/6", "cov_pct": 83,
        "acc": 4.0, "com": 3.8, "rel": 4.2,
        "generated": "El Reporte Consolidado indica focos de mitigación recurrentes en las RCAs que suelen traducirse en compromisos voluntarios. Destacan medidas de conservación de Fauna Protegida (46 menciones), protección y eficiencia de Recursos Hídricos y Acuíferos (32 menciones), monitoreos preventivos de la Calidad del Aire (26 menciones) y compromisos de Consulta Indígena (28% de proyectos del portafolio) para implementar planes inclusivos con comunidades.",
        "reference": "Fondos de desarrollo comunitario, empleo local preferente en fase de construcción, revegetación y restauración de áreas perturbadas, donaciones de equipamiento o infraestructura, y en algunos casos financiamiento de estudios científicos locales.",
        "feedback": "Asocia adecuadamente los compromisos voluntarios reportados en las RCAs con los focos de impacto y estadísticas agregadas en el Reporte Consolidado.",
    },
    {
        "q": "⚡ ¿Qué porcentaje de proyectos del portafolio depende de plantas desaladoras o el uso directo de agua de mar?",
        "cat": "spanning",
        "mrr": 1.00, "ndcg": 1.00, "cov": "5/5", "cov_pct": 100,
        "acc": 5.0, "com": 5.0, "rel": 5.0,
        "generated": "En el contexto del análisis del portafolio de megaproyectos mineros del SEIA, se ha identificado que de un total de 91 proyectos analizados, 9 de ellos están asociados con infraestructura de plantas desaladoras o hacen uso directo de agua de mar. Esto equivale aproximadamente al 9.89% del portafolio.",
        "reference": "El portafolio de 91 megaproyectos contiene exactamente 9 proyectos que contemplan plantas desaladoras o el uso de agua de mar, lo que equivale al 9.89% del total de proyectos registrados.",
        "feedback": "Al enrutarse por la vía global y contrastarse en la etapa de verificación, mantiene exactitud en el conteo (9 de 91 = 9.89%).",
    },
    {
        "q": "⚡ ¿Quiénes son los tres titulares (empresas) con mayor cantidad de proyectos en el portafolio y cuánta inversión representan conjuntamente?",
        "cat": "spanning",
        "mrr": 1.00, "ndcg": 1.00, "cov": "4/5", "cov_pct": 80,
        "acc": 3.0, "com": 3.5, "rel": 4.0,
        "generated": "Según la evaluación base previa al verificador, los tres titulares principales fueron confundidos en el conteo pese a calcular la inversión acumulada ($6,589.40 MM USD).",
        "reference": "Los tres titulares con mayor cantidad de proyectos en el portafolio son SQM S.A. (3 proyectos), Compañía Contractual Minera Candelaria (2 proyectos) y Compañía Minera Teck Quebrada Blanca S.A. (2 proyectos), con una inversión conjunta de $6,589.40 millones de USD.",
        "feedback": "Este caso evidenció la importancia de incorporar el lazo de verificación contra evidencia antes de responder al usuario final.",
    },
]

# ── Estilos CSS (alineados con la estética ejecutiva de V1) ──────────────────

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;500;600;700;800&display=swap');

.stApp {
    background-color: #f7f7f9;
    color: #1f2937;
    font-family: 'Plus Jakarta Sans', -apple-system, sans-serif !important;
}
html, body, [class*="css"], button, input, select, textarea {
    font-family: 'Plus Jakarta Sans', sans-serif !important;
}

.block-container {
    padding-top: 1.4rem !important;
    padding-bottom: 1.5rem !important;
}

[data-testid="stForm"] {
    background: #ffffff;
    border: 1px solid #e5e7eb;
    border-radius: 12px;
    padding: 12px 14px;
    box-shadow: 0 1px 2px 0 rgba(0,0,0,0.03);
}
.query-box-label {
    font-size: 13px;
    font-weight: 700;
    color: #0f172a;
    margin: 0 0 8px 0;
    display: flex;
    align-items: center;
    gap: 8px;
    flex-wrap: wrap;
    line-height: 1.3;
}
.step-pill-badge {
    font-size: 10px;
    font-weight: 800;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    background: #2563eb;
    color: #ffffff;
    padding: 3px 9px;
    border-radius: 999px;
    line-height: 1.2;
    flex-shrink: 0;
}
.step-pill-badge.step-pill-secondary {
    background: #e2e8f0;
    color: #334155;
}

.mockup-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 0.75rem;
    width: 100%;
    background: #ffffff;
    padding: 13px 20px;
    border-radius: 16px;
    box-shadow: 0 1px 3px 0 rgba(0,0,0,0.05), 0 1px 2px 0 rgba(0,0,0,0.03);
    border-left: 5px solid #2563eb;
    gap: 16px;
    flex-wrap: wrap;
}
.mockup-title { font-size: 18px; font-weight: 700; letter-spacing: -0.02em; margin: 0; color: #111827 !important; }
.mockup-sub { font-size: 12px; color: #4b5563 !important; margin: 4px 0 0 0; }
.mockup-badge {
    font-size: 11px; font-weight: 600; background: #eff6ff; color: #1e40af;
    padding: 6px 14px; border-radius: 999px; white-space: nowrap; border: 1px solid #dbeafe;
}

.compare-panel {
    background: #ffffff; border: 1px solid #e5e7eb; border-radius: 16px;
    overflow: hidden; margin-bottom: 12px;
    box-shadow: 0 4px 6px -1px rgba(0,0,0,0.05), 0 2px 4px -1px rgba(0,0,0,0.02);
}
.panel-header {
    padding: 13px 18px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    flex-wrap: wrap;
}
.panel-header-norag {
    background: linear-gradient(90deg, #fef2f2 0%, #fff7f7 100%);
    border-bottom: 2px solid #fecaca;
}
.panel-header-rag {
    background: linear-gradient(90deg, #eff6ff 0%, #f8fbff 100%);
    border-bottom: 2px solid #bfdbfe;
}
.panel-header-left {
    display: flex;
    align-items: center;
    gap: 10px;
    min-width: 0;
    flex-wrap: wrap;
}
.panel-badge {
    font-size: 11px;
    font-weight: 800;
    padding: 4px 11px;
    border-radius: 999px;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    white-space: nowrap;
}
.badge-norag { background: #dc2626; color: #ffffff; box-shadow: 0 1px 2px rgba(220,38,38,0.28); }
.badge-rag   { background: #2563eb; color: #ffffff; box-shadow: 0 1px 2px rgba(37,99,235,0.28); }
.panel-header-label {
    font-size: 15.5px;
    font-weight: 800;
    letter-spacing: -0.015em;
    line-height: 1.25;
}
.panel-header-sub {
    font-size: 10.5px;
    font-weight: 600;
    color: #64748b;
    background: rgba(255,255,255,0.85);
    border: 1px solid #e2e8f0;
    padding: 2px 8px;
    border-radius: 999px;
    white-space: nowrap;
}
.panel-header-right {
    display: flex;
    align-items: center;
    gap: 6px;
    flex-wrap: wrap;
}
.mem-header-pill {
    font-size: 10px;
    font-weight: 700;
    padding: 2px 8px;
    border-radius: 999px;
    white-space: nowrap;
    background: #f8fafc;
    color: #475569;
    border: 1px solid #cbd5e1;
}
.mem-header-pill.mem-pill-warn {
    background: #fffbeb;
    color: #92400e;
    border-color: #fcd34d;
}
.mem-header-pill.mem-pill-full {
    background: #fef2f2;
    color: #991b1b;
    border-color: #fca5a5;
}
.panel-body {
    padding: 16px 18px; min-height: 210px; max-height: 580px; overflow-y: auto;
    display: flex; flex-direction: column; gap: 12px;
}
.chat-turn {
    display: flex; flex-direction: column; gap: 8px;
    padding-bottom: 12px; border-bottom: 1px dashed #e5e7eb;
}
.chat-turn:last-child { border-bottom: none; padding-bottom: 0; }
.msg-user {
    align-self: flex-end; background: #f3f4f6; color: #1f2937;
    font-size: 12px; font-weight: 500; padding: 8px 14px;
    border-radius: 12px 12px 0 12px; max-width: 88%; line-height: 1.5; border: 1px solid #e5e7eb;
}
.msg-norag {
    font-size: 12px; color: #7f1d1d; background: #fff5f5; border: 1px solid #fee2e2;
    padding: 12px 16px; border-radius: 0 12px 12px 12px; line-height: 1.6;
}
.msg-rag {
    font-size: 12px; color: #1f2937; background: #fcfdfe; border: 1px solid #e0e7ff;
    padding: 12px 16px; border-radius: 0 12px 12px 12px; line-height: 1.6;
}
.msg-guardrail {
    font-size: 12px; color: #92400e; background: #fffbeb; border: 1px solid #fcd34d;
    padding: 12px 16px; border-radius: 0 12px 12px 12px; line-height: 1.6;
}
.memory-rewrite-pill {
    align-self: flex-end; font-size: 9.5px; color: #1e40af; background: #eff6ff;
    border: 1px solid #bfdbfe; border-radius: 8px; padding: 3px 9px; max-width: 92%;
}
.hallucination-flag {
    display: inline-flex; align-items: center; gap: 6px; font-size: 10px; font-weight: 600;
    color: #991b1b; background: #fef2f2; border: 1px solid #fecaca;
    border-radius: 8px; padding: 4px 10px; margin-top: 2px; align-self: flex-start;
}

.sources-section { margin-top: 8px; border-top: 1px solid #f3f4f6; padding-top: 10px; }
.sources-label {
    font-size: 10px; font-weight: 700; color: #6b7280;
    text-transform: uppercase; letter-spacing: 0.08em; margin-bottom: 6px;
}
.source-cards { max-height: 260px; overflow-y: auto; padding-right: 4px; }
.source-card {
    padding: 9px 12px; border-radius: 10px; background: #f8fafc;
    border: 1px solid #e2e8f0; margin-bottom: 6px;
    transition: border-color 0.15s ease, background 0.15s ease;
}
details.source-card { padding: 0; }
details.source-card:hover { border-color: #bfdbfe; }
details.source-card[open] { background: #ffffff; border-color: #93c5fd; box-shadow: 0 2px 6px rgba(37,99,235,0.08); }
summary.source-summary {
    list-style: none; cursor: pointer; padding: 9px 12px;
    display: flex; justify-content: space-between; align-items: center; gap: 8px;
}
summary.source-summary::-webkit-details-marker { display: none; }
.source-doc { font-size: 11px; font-weight: 700; color: #1e3a8a; margin: 0; line-height: 1.35; }
.source-proj { font-weight: 600; color: #334155; }
.source-meta { font-size: 9.5px; color: #475569; margin: 2px 0 0 0; line-height: 1.35; }
.source-badges { display: flex; align-items: center; gap: 5px; flex-shrink: 0; flex-wrap: wrap; justify-content: flex-end; }
.source-rca-badge {
    font-size: 9.5px; font-weight: 700; color: #1e40af; background: #eff6ff;
    border: 1px solid #bfdbfe; padding: 2px 7px; border-radius: 999px; white-space: nowrap;
}
.source-expand-pill {
    font-size: 9.5px; font-weight: 600; color: #475569; background: #f1f5f9;
    border: 1px solid #e2e8f0; padding: 2px 7px; border-radius: 999px; white-space: nowrap;
}
details.source-card[open] .source-expand-pill {
    color: #1d4ed8; background: #eff6ff; border-color: #bfdbfe;
}
.source-snippet-wrap {
    padding: 0 12px 10px 12px; border-top: 1px dashed #e2e8f0; margin-top: 2px;
    display: flex; flex-direction: column; gap: 6px; padding-top: 8px;
}
.source-snippet-item {
    font-size: 10.5px; color: #334155; line-height: 1.55;
    background: #f8fafc; border-left: 3px solid #2563eb;
    border-radius: 0 6px 6px 0; padding: 6px 10px; word-break: break-word;
}

.st-key-presets_card {
    background: #ffffff;
    border: 1px solid #e5e7eb;
    border-radius: 12px;
    padding: 12px 14px;
    box-shadow: 0 1px 2px 0 rgba(0,0,0,0.03);
}
.st-key-presets_card [data-testid="stForm"] {
    background: transparent;
    border: none;
    padding: 0;
    box-shadow: none;
}
/* Dropdown abierto: salto de línea en opciones largas (React Aria 1.59+ y BaseWeb 1.50) */
[role="listbox"],
[data-testid="stSelectboxVirtualDropdown"] {
    max-height: 460px !important;
    overflow-y: auto !important;
    overflow-x: hidden !important;
}
[role="listbox"] > div:not([role="option"]),
[role="listbox"] > div:not([role="option"]) > div:not([role="option"]),
[role="listbox"] [role="presentation"],
[data-testid="stSelectboxVirtualDropdown"] > div,
[data-testid="stSelectboxVirtualDropdown"] > div > div {
    position: static !important;
    top: auto !important;
    left: auto !important;
    transform: none !important;
    height: auto !important;
    max-height: none !important;
    overflow: visible !important;
}
[role="listbox"] [role="option"],
[data-testid="stSelectboxVirtualDropdown"] [role="option"] {
    position: static !important;
    top: auto !important;
    left: auto !important;
    transform: none !important;
    height: auto !important;
    min-height: 36px !important;
    max-height: none !important;
    white-space: normal !important;
    overflow: visible !important;
    text-overflow: unset !important;
    overflow-wrap: break-word !important;
    word-break: break-word !important;
    line-height: 1.42 !important;
    padding: 8px 12px !important;
    align-items: flex-start !important;
    border-bottom: 1px solid #f1f5f9 !important;
}
[role="listbox"] [role="option"] div,
[role="listbox"] [role="option"] span,
[role="listbox"] [role="option"] p,
[data-testid="stSelectboxVirtualDropdown"] [role="option"] div,
[data-testid="stSelectboxVirtualDropdown"] [role="option"] span,
[data-testid="stSelectboxVirtualDropdown"] [role="option"] p {
    display: block !important;
    position: static !important;
    flex: 1 1 auto !important;
    width: auto !important;
    min-width: 0 !important;
    max-width: 100% !important;
    height: auto !important;
    max-height: none !important;
    white-space: normal !important;
    overflow: visible !important;
    text-overflow: unset !important;
    overflow-wrap: break-word !important;
    word-break: break-word !important;
    line-height: 1.42 !important;
}

/* Flujo RAG SVG con flechas y lazos de retroalimentación */
.flow-panel {
    background: #ffffff; border: 1px solid #e5e7eb; border-radius: 16px;
    padding: 16px 20px; margin-top: 14px; box-shadow: 0 1px 3px 0 rgba(0,0,0,0.05);
}
.flow-label {
    font-size: 11px; font-weight: 700; color: #374151;
    letter-spacing: 0.08em; text-transform: uppercase; margin-bottom: 10px;
    display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 8px;
}
.flow-legend { font-size: 9.5px; font-weight: 500; text-transform: none; letter-spacing: 0; color: #6b7280; }
.flow-svg-wrap {
    width: 100%;
    overflow-x: auto;
    padding: 2px 0 4px 0;
}
.flow-svg-wrap svg {
    width: 100%;
    min-width: 820px;
    height: auto;
    display: block;
}
.flow-stage {
    position: relative;
    width: 100%;
    min-width: 820px;
}
.svg-hotspot {
    position: absolute;
    border-radius: 12px;
    cursor: help;
    border: 2px solid transparent;
    background: transparent;
    transition: border-color 0.16s ease, box-shadow 0.16s ease, background 0.16s ease;
    z-index: 10;
}
.svg-hotspot:hover,
.svg-hotspot:focus {
    border-color: #2563eb;
    background: rgba(37, 99, 235, 0.04);
    box-shadow: 0 8px 20px -4px rgba(37, 99, 235, 0.22);
    outline: none;
    z-index: 50;
}
.flow-tip {
    position: absolute;
    width: 340px;
    background: #0f172a;
    color: #f8fafc;
    border: 1px solid #334155;
    border-radius: 11px;
    padding: 12px 14px;
    box-shadow: 0 14px 32px rgba(15, 23, 42, 0.34);
    opacity: 0;
    visibility: hidden;
    pointer-events: none;
    z-index: 100;
    text-align: left;
    transition: opacity 0.16s ease, transform 0.16s ease;
}
.flow-tip.tip-down { top: calc(100% + 9px); }
.flow-tip.tip-up { bottom: calc(100% + 9px); }
.flow-tip.tip-align-left,
.mini-tip.tip-align-left { left: 0; }
.flow-tip.tip-align-center,
.mini-tip.tip-align-center { left: 50%; transform: translateX(-50%); }
.flow-tip.tip-align-right,
.mini-tip.tip-align-right { right: 0; }
.svg-hotspot:hover .flow-tip,
.svg-hotspot:focus .flow-tip {
    opacity: 1;
    visibility: visible;
}
.tip-head {
    font-size: 11px;
    font-weight: 700;
    color: #93c5fd;
    margin: 0 0 4px 0;
}
.tip-body {
    font-size: 10.5px;
    color: #e2e8f0;
    line-height: 1.5;
    margin: 0 0 6px 0;
}
.tip-tech {
    font-size: 9.5px;
    color: #cbd5e1;
    background: rgba(148, 163, 184, 0.14);
    border: 1px solid rgba(148, 163, 184, 0.22);
    border-radius: 6px;
    padding: 4px 7px;
    line-height: 1.38;
    margin: 0;
}
.tip-live-box {
    margin-top: 7px;
    background: rgba(30, 41, 59, 0.92);
    border: 1px solid rgba(96, 165, 250, 0.38);
    border-radius: 7px;
    padding: 7px 9px;
}
.tip-live-title {
    font-size: 9px;
    font-weight: 800;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    color: #93c5fd;
    margin: 0 0 4px 0;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 6px;
}
.tip-live-text {
    font-size: 9.5px;
    color: #f1f5f9;
    line-height: 1.42;
    margin: 0;
    word-break: break-word;
}
.tip-live-tag {
    display: inline-block;
    font-size: 8.5px;
    font-weight: 700;
    padding: 1px 6px;
    border-radius: 999px;
    margin-right: 4px;
    background: rgba(59, 130, 246, 0.25);
    color: #bfdbfe;
    border: 1px solid rgba(96, 165, 250, 0.45);
    vertical-align: middle;
}
.tip-live-tag.tag-amber {
    background: rgba(245, 158, 11, 0.22);
    color: #fde68a;
    border-color: rgba(251, 191, 36, 0.45);
}
.tip-live-tag.tag-green {
    background: rgba(34, 197, 94, 0.2);
    color: #bbf7d0;
    border-color: rgba(74, 222, 128, 0.45);
}
.tip-live-tag.tag-indigo {
    background: rgba(99, 102, 241, 0.24);
    color: #c7d2fe;
    border-color: rgba(129, 140, 248, 0.45);
}
.tip-live-list {
    margin: 3px 0 0 0;
    padding-left: 16px;
    font-size: 9.5px;
    color: #f1f5f9;
    line-height: 1.42;
}
.tip-live-list li {
    margin-bottom: 3px;
    word-break: break-word;
}
.tip-live-list li:last-child {
    margin-bottom: 0;
}
.trace-row {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    margin-top: 10px;
    padding-top: 10px;
    border-top: 1px dashed #e5e7eb;
}
.trace-chip {
    font-size: 10px;
    line-height: 1.4;
    padding: 5px 10px;
    border-radius: 8px;
    background: #f8fafc;
    border: 1px solid #e2e8f0;
    color: #334155;
}
.trace-chip.chip-blue { background: #eff6ff; border-color: #bfdbfe; color: #1e3a8a; }
.trace-chip.chip-green { background: #f0fdf4; border-color: #bbf7d0; color: #166534; }
.trace-chip.chip-amber { background: #fffbeb; border-color: #fde68a; color: #92400e; }
.trace-chip.chip-indigo { background: #eef2ff; border-color: #c7d2fe; color: #3730a3; }

/* Evaluación y footer */
.metric-value { font-size: 24px; font-weight: 800; line-height: 1; }
.color-green { color: #15803d; }
.color-blue { color: #1d4ed8; }
.score-bar-wrap { background: #e5e7eb; border-radius: 999px; height: 5px; overflow: hidden; margin-top: 8px; }
.score-bar { height: 100%; border-radius: 999px; }
.bar-green { background: #22c55e; }
.bar-blue { background: #3b82f6; }
.sidebar-card {
    background: #ffffff; border: 1px solid #e5e7eb; border-radius: 16px;
    padding: 14px; margin-bottom: 12px; box-shadow: 0 1px 2px 0 rgba(0,0,0,0.05);
}
.sidebar-label {
    font-size: 10px; font-weight: 700; color: #6b7280;
    letter-spacing: 0.08em; text-transform: uppercase; margin-bottom: 10px;
}
.mockup-table {
    width: 100%; border-collapse: collapse; background: #fff;
    border: 1px solid #e5e7eb; border-radius: 16px; overflow: hidden;
    font-size: 11.5px; box-shadow: 0 1px 3px 0 rgba(0,0,0,0.05);
}
.mockup-table th {
    background: #f9fafb; border-bottom: 1px solid #e5e7eb; padding: 10px 16px;
    font-size: 10px; font-weight: 700; color: #4b5563; text-transform: uppercase;
    letter-spacing: 0.08em; text-align: left;
}
.mockup-table td { padding: 12px 16px; border-bottom: 1px solid #f3f4f6; color: #374151; }
.mockup-table tr:last-child td { border-bottom: none; }
.mockup-pill-cat { font-size: 9.5px; font-weight: 600; padding: 3px 9px; border-radius: 999px; display: inline-block; }
.cat-direct_fact { background: #eff6ff; color: #1e40af; }
.cat-conditional { background: #f0fdf4; color: #166534; }
.cat-temporal { background: #EEF5FC; color: #0C447C; }
.cat-comparative { background: #F3F0FA; color: #4A2D8B; }
.cat-spanning { background: #FDE8E8; color: #8B1A1A; }
.mockup-score-pill { font-size: 10px; font-weight: 600; padding: 2px 6px; border-radius: 4px; display: inline-block; }
.score-hi { background: #EAF3DE; color: #27500A; }
.score-mid { background: #FFF5E0; color: #7A4500; }
.score-lo { background: #FDE8E8; color: #8B1A1A; }

/* Resumen visual superior (cómo funciona en 4 pasos) */
.how-strip {
    background: #ffffff; border: 1px solid #e5e7eb; border-radius: 14px;
    padding: 11px 16px; margin-bottom: 0.75rem;
    box-shadow: 0 1px 2px rgba(0,0,0,0.03);
    overflow: visible; position: relative; z-index: 30;
}
.how-text {
    font-size: 11.5px; color: #374151; line-height: 1.5; margin: 0 0 8px 0;
}
.mini-flow {
    display: flex; align-items: center; gap: 6px; flex-wrap: wrap;
}
.mini-step {
    position: relative; cursor: help;
    display: inline-flex; align-items: center; gap: 6px; background: #f8fafc;
    border: 1px solid #e2e8f0; border-radius: 9px; padding: 5px 10px;
    font-size: 10.5px; color: #1e293b; flex: 1 1 170px;
    transition: border-color 0.16s ease, box-shadow 0.16s ease, background 0.16s ease;
}
.mini-step:hover,
.mini-step:focus {
    border-color: #3b82f6; background: #eff6ff;
    box-shadow: 0 3px 10px rgba(37, 99, 235, 0.12);
    outline: none;
}
.mini-tip {
    position: absolute; top: calc(100% + 8px); width: 260px;
    background: #0f172a; color: #f8fafc; border: 1px solid #334155;
    border-radius: 10px; padding: 10px 12px; font-size: 10.5px; line-height: 1.48;
    box-shadow: 0 12px 28px rgba(15, 23, 42, 0.28);
    opacity: 0; visibility: hidden; pointer-events: none; z-index: 1000;
    transition: opacity 0.16s ease, transform 0.16s ease;
}
.mini-step:hover .mini-tip,
.mini-step:focus .mini-tip {
    opacity: 1; visibility: visible;
}
.mini-step-num {
    font-size: 9.5px; font-weight: 800; color: #2563eb; background: #eff6ff;
    border: 1px solid #bfdbfe; border-radius: 999px; padding: 1px 6px; flex-shrink: 0;
}
.mini-step-sub {
    font-size: 9.2px; color: #64748b; display: block; line-height: 1.25;
}
.mini-arrow {
    color: #93c5fd; font-weight: 700; font-size: 12px; flex: 0 0 auto;
}

/* Sección inferior explicativa: contexto, alcance y glosario */
.context-guide-panel {
    background: #ffffff; border: 1px solid #e5e7eb; border-left: 4px solid #2563eb;
    border-radius: 16px; padding: 18px 20px; margin-top: 18px;
    box-shadow: 0 1px 3px rgba(0,0,0,0.04);
}
.context-guide-title {
    font-size: 12.5px; font-weight: 700; color: #111827; margin: 0 0 8px 0;
}
.context-guide-text {
    font-size: 11.5px; color: #374151; line-height: 1.65; margin: 0 0 12px 0;
}
.scope-grid {
    display: grid; grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 10px; margin-bottom: 14px;
}
@media (max-width: 720px) {
    .scope-grid { grid-template-columns: 1fr; }
}
.scope-box {
    background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 10px;
    padding: 10px 12px; font-size: 10.8px; color: #334155; line-height: 1.55;
}
.glossary-label {
    font-size: 10.5px; font-weight: 700; color: #4b5563;
    text-transform: uppercase; letter-spacing: 0.07em; margin: 0 0 8px 0;
}
.glossary-grid {
    display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 10px;
}
@media (max-width: 960px) {
    .glossary-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
}
@media (max-width: 560px) {
    .glossary-grid { grid-template-columns: 1fr; }
}
.glossary-card {
    background: #f9fafb; border: 1px solid #e5e7eb; border-radius: 10px;
    padding: 10px 12px;
}
.glossary-term {
    font-size: 11px; font-weight: 800; color: #1e3a8a; margin: 0 0 2px 0;
}
.glossary-full {
    font-size: 9.5px; font-weight: 600; color: #2563eb; margin: 0 0 4px 0;
}
.glossary-desc {
    font-size: 10px; color: #4b5563; line-height: 1.48; margin: 0;
}

.app-footer {
    margin-top: 20px; padding: 12px 18px; background: #ffffff;
    border: 1px solid #e5e7eb; border-radius: 12px;
    display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 10px;
}
.footer-left { font-size: 10.5px; font-weight: 700; color: #6b7280; text-transform: uppercase; letter-spacing: 0.08em; }
.api-badges { display: flex; align-items: center; flex-wrap: wrap; gap: 6px; font-size: 10px; color: #374151; }
.api-badge { display: inline-flex; align-items: center; gap: 5px; }
.api-badge-dot { width: 6px; height: 6px; border-radius: 50%; display: inline-block; }
.footer-sep { color: #d1d5db; }
</style>
""", unsafe_allow_html=True)


# ── Helper de renderizado del Flujo RAG SVG (flechas reales + lazos) ─────────

_SVG_PALETTE: Dict[str, Dict[str, str]] = {
    "idle": {
        "bg": "#f8fafc",
        "stroke": "#cbd5e1",
        "pill_bg": "#e2e8f0",
        "pill_fg": "#475569",
        "title": "#0f172a",
        "body": "#475569",
        "footer": "#64748b",
    },
    "active": {
        "bg": "#eff6ff",
        "stroke": "#3b82f6",
        "pill_bg": "#2563eb",
        "pill_fg": "#ffffff",
        "title": "#1e3a8a",
        "body": "#1e40af",
        "footer": "#2563eb",
    },
    "blocked": {
        "bg": "#fffbeb",
        "stroke": "#f59e0b",
        "pill_bg": "#d97706",
        "pill_fg": "#ffffff",
        "title": "#92400e",
        "body": "#78350f",
        "footer": "#b45309",
    },
    "verified": {
        "bg": "#f0fdf4",
        "stroke": "#16a34a",
        "pill_bg": "#15803d",
        "pill_fg": "#ffffff",
        "title": "#14532d",
        "body": "#166534",
        "footer": "#15803d",
    },
    "corrected": {
        "bg": "#eef2ff",
        "stroke": "#6366f1",
        "pill_bg": "#4f46e5",
        "pill_fg": "#ffffff",
        "title": "#312e81",
        "body": "#3730a3",
        "footer": "#4f46e5",
    },
}


def _svg_node(
    x: int,
    y: int,
    num: str,
    title: str,
    desc: str,
    footer: str,
    state: str = "idle",
    badge: str = "",
) -> str:
    """Construye una tarjeta SVG válida con salto de línea controlado (240x112)."""
    p = _SVG_PALETTE.get(state, _SVG_PALETTE["idle"])
    lines = textwrap.wrap(desc, width=32)[:2]
    t_esc = html.escape(title, quote=True)
    n_esc = html.escape(num, quote=True)
    f_esc = html.escape(footer[:38], quote=True)
    parts = [
        f'<rect x="{x + 1}" y="{y + 2}" width="240" height="112" rx="12" fill="#0f172a" fill-opacity="0.04"/>',
        f'<rect x="{x}" y="{y}" width="240" height="112" rx="12" fill="{p["bg"]}" stroke="{p["stroke"]}" stroke-width="1.6"/>',
        f'<rect x="{x + 12}" y="{y + 11}" width="32" height="19" rx="9" fill="{p["pill_bg"]}"/>',
        f'<text x="{x + 28}" y="{y + 24}" text-anchor="middle" font-family="Plus Jakarta Sans, sans-serif" font-size="10" font-weight="700" fill="{p["pill_fg"]}">{n_esc}</text>',
    ]
    if badge:
        b_esc = html.escape(badge[:16], quote=True)
        bw = max(46, len(badge[:16]) * 6 + 14)
        bx = x + 240 - 12 - bw
        parts.append(
            f'<rect x="{bx}" y="{y + 11}" width="{bw}" height="19" rx="9" fill="#ffffff" stroke="{p["stroke"]}" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{bx + bw // 2}" y="{y + 24}" text-anchor="middle" font-family="Plus Jakarta Sans, sans-serif" font-size="9.5" font-weight="600" fill="{p["footer"]}">{b_esc}</text>'
        )
    parts.append(
        f'<text x="{x + 12}" y="{y + 50}" font-family="Plus Jakarta Sans, sans-serif" font-size="13" font-weight="700" fill="{p["title"]}">{t_esc}</text>'
    )
    for i, ln in enumerate(lines):
        ln_esc = html.escape(ln, quote=True)
        parts.append(
            f'<text x="{x + 12}" y="{y + 69 + i * 15}" font-family="Plus Jakarta Sans, sans-serif" font-size="11" fill="{p["body"]}">{ln_esc}</text>'
        )
    parts.append(
        f'<line x1="{x + 12}" y1="{y + 92}" x2="{x + 228}" y2="{y + 92}" stroke="{p["stroke"]}" stroke-opacity="0.3" stroke-width="1"/>'
    )
    parts.append(
        f'<text x="{x + 12}" y="{y + 105}" font-family="Plus Jakarta Sans, sans-serif" font-size="9.5" font-weight="600" fill="{p["footer"]}">{f_esc}</text>'
    )
    return "".join(parts)


def _dedupe_sources(raw_sources: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Agrupa y deduplica citas por documento oficial (doc, titular/proyecto), conservando hasta 3 extractos."""
    deduped: List[Dict[str, Any]] = []
    index_by_key: Dict[Any, int] = {}

    def _parse_score(val: Any) -> Optional[float]:
        try:
            return float(val)
        except (TypeError, ValueError):
            return None

    def _extract_snippets(item: Dict[str, Any]) -> List[str]:
        out: List[str] = []
        raw_list = item.get("snippets")
        if isinstance(raw_list, list):
            for sn in raw_list:
                s_clean = str(sn or "").strip()
                if s_clean and s_clean not in out:
                    out.append(s_clean)
        single = str(item.get("snippet") or "").strip()
        if single and single not in out:
            out.append(single)
        return out

    for src in raw_sources:
        key = (
            str(src.get("doc") or "").strip(),
            str(src.get("titular") or src.get("proyecto") or "").strip(),
        )
        incoming_snips = _extract_snippets(src)
        if key not in index_by_key:
            index_by_key[key] = len(deduped)
            entry = dict(src)
            if incoming_snips:
                entry["snippets"] = incoming_snips[:3]
            deduped.append(entry)
        else:
            existing_idx = index_by_key[key]
            existing = deduped[existing_idx]
            merged_snips = _extract_snippets(existing)
            for sn in incoming_snips:
                if sn not in merged_snips and len(merged_snips) < 3:
                    merged_snips.append(sn)
            old_sc = _parse_score(existing.get("score"))
            new_sc = _parse_score(src.get("score"))
            if new_sc is not None and (old_sc is None or new_sc > old_sc):
                updated = dict(src)
                if merged_snips:
                    updated["snippets"] = merged_snips
                deduped[existing_idx] = updated
            elif merged_snips:
                existing["snippets"] = merged_snips
    return deduped


def _format_filter_short(exp_steps: List[Dict[str, Any]]) -> str:
    """Devuelve una etiqueta compacta (<= 38 caracteres) del pre-filtro aplicado en el paso 04."""
    first_filter = ""
    for st_item in exp_steps:
        fu = str(st_item.get("filter_used") or "").strip()
        if fu:
            first_filter = fu
            break
    if not first_filter:
        return "Sin filtro de proyecto"
    if "fallback_unfiltered" in first_filter:
        return "Filtro ampliado (respaldo)"
    for field in ("proyecto", "region", "estado"):
        m = re.search(rf"{field}\s*=\s*'((?:''|[^'])*)'", first_filter)
        if m:
            val = m.group(1).replace("''", "'").strip()
            short_val = val[:28] + ("…" if len(val) > 28 else "")
            return f"Filtro: {short_val}"
    short_raw = first_filter[:28] + ("…" if len(first_filter) > 28 else "")
    return f"Filtro: {short_raw}"


def _build_pipeline_svg(last_turn: Optional[Dict[str, Any]], memory_used: int) -> str:
    """Genera el diagrama SVG de 6 agentes conectados (viewBox 0 0 1140 376) con lazos de retroalimentación."""
    c_01_02 = c_02_03 = c_02_04 = c_03_05 = c_04_05 = c_05_06 = "#94a3b8"
    mem_color, mem_bg, mem_fg, mem_stroke = "#94a3b8", "#f8fafc", "#64748b", "#cbd5e1"
    fb_color, fb_bg, fb_fg, fb_stroke = "#94a3b8", "#f8fafc", "#64748b", "#cbd5e1"
    qa_color, qa_bg, qa_fg, qa_stroke = "#94a3b8", "#f8fafc", "#64748b", "#cbd5e1"
    qa_label = "auditoría QA (en 2+ ramas)"
    dash_01_02 = ""
    blocked_stop = ""

    if not last_turn:
        nodes = [
            _svg_node(24, 132, "01", "Guardrails & Memoria", f"Valida ámbito minero y contexto ({MAX_HISTORY_TURNS} turnos)", "Estado: esperando consulta"),
            _svg_node(308, 132, "02", "Orquestador", "Enruta y divide preguntas compuestas en ramas", "Planifica ejecución paralela"),
            _svg_node(592, 26, "03", "Agente Documental", "Pre-filtro + Híbrido (Vector + BM25) + RankGPT", "Citas con extracto oficial", badge="Híbrido"),
            _svg_node(592, 238, "04", "Agente Portafolio Global", "Consulta métricas agregadas de los 91 proyectos", "Totales, rankings y porcentajes"),
            _svg_node(876, 26, "05", "Síntesis", "Integra ramas y citas en respuesta ejecutiva", "gpt-4o (2+ ramas) · directa (1)", badge="Síntesis"),
            _svg_node(876, 238, "06", "Agente QA", "Audita la síntesis solo en consultas de 2+ ramas", "Limpia jerga en todos los turnos", badge="2+ ramas"),
        ]
    else:
        steps: List[Dict[str, Any]] = last_turn.get("steps") or []
        is_blocked = bool(last_turn.get("blocked", False))
        rewritten = str(last_turn.get("standalone_query") or last_turn.get("user_query") or "")
        was_rewritten = (
            not is_blocked
            and rewritten.strip().lower() != str(last_turn.get("user_query") or "").strip().lower()
        )
        exp_steps = [s for s in steps if s.get("agent") == "Expedientes"]
        direct_exp_steps = [s for s in exp_steps if not s.get("feedback_from")]
        glb_steps = [s for s in steps if s.get("agent") == "ReporteConsolidado"]
        ver_step = next((s for s in steps if s.get("agent") == "Verificador"), None)
        guard_step = next((s for s in steps if s.get("agent") == "Guardrail"), None)
        fb_steps = [s for s in exp_steps if s.get("feedback_from")]
        total_sub = len(exp_steps) + len(glb_steps)
        unique_exp_sources = _dedupe_sources([src for s in exp_steps for src in (s.get("sources") or [])])
        n_exp_unique = len(unique_exp_sources)
        unique_total_sources = _dedupe_sources(last_turn.get("sources") or [])
        n_total_sources = len(unique_total_sources)
        glb_time = sum(float(s.get("time_seconds", 0.0)) for s in glb_steps)
        guard_t = float(guard_step.get("time_seconds", 0.0)) if guard_step else 0.0

        if is_blocked:
            reason = str(last_turn.get("block_reason") or "fuera_de_tema")
            n1 = _svg_node(
                24, 132, "01", "Guardrails & Memoria",
                f"Bloqueada ({reason}) antes de consultar datos",
                "Flujo detenido por seguridad",
                state="blocked", badge=f"{guard_t:.2f}s" if guard_step else "Bloqueada",
            )
            n2 = _svg_node(308, 132, "02", "Orquestador", "Omitido por bloqueo preventivo", "No ejecutado")
            n3 = _svg_node(592, 26, "03", "Agente Documental", "Omitido por bloqueo preventivo", "0 lecturas")
            n4 = _svg_node(592, 238, "04", "Agente Portafolio Global", "Omitido por bloqueo preventivo", "0 lecturas")
            n5 = _svg_node(876, 26, "05", "Síntesis", "Omitido por bloqueo preventivo", "Aviso de ámbito directo")
            n6 = _svg_node(876, 238, "06", "Agente QA", "Omitido por bloqueo preventivo", "No ejecutado")
            c_01_02 = "#f59e0b"
            dash_01_02 = ' stroke-dasharray="5 4"'
            blocked_stop = (
                '<circle cx="286" cy="188" r="10" fill="#fffbeb" stroke="#d97706" stroke-width="1.8"/>'
                '<text x="286" y="192" text-anchor="middle" font-family="Plus Jakarta Sans, sans-serif" font-size="11" font-weight="800" fill="#b45309">✕</text>'
            )
            c_02_03 = c_02_04 = c_03_05 = c_04_05 = c_05_06 = "#cbd5e1"
            qa_color, qa_bg, qa_fg, qa_stroke = "#cbd5e1", "#f8fafc", "#94a3b8", "#e2e8f0"
            qa_label = "omitido por bloqueo"
        else:
            s1_desc = (
                "Consulta reescrita usando el contexto previo"
                if was_rewritten
                else f"Ámbito válido · memoria {memory_used}/{MAX_HISTORY_TURNS}"
            )
            n1 = _svg_node(
                24, 132, "01", "Guardrails & Memoria", s1_desc,
                "Reescritura contextual aplicada" if was_rewritten else f"{memory_used}/{MAX_HISTORY_TURNS} turnos en sesión",
                state="active", badge="Reescrita" if was_rewritten else "Válido",
            )
            if exp_steps and glb_steps:
                target_lbl = "documentos + resumen"
            elif glb_steps:
                target_lbl = "resumen global"
            else:
                target_lbl = "documentos detallados"
            n2 = _svg_node(
                308, 132, "02", "Orquestador",
                f"{total_sub} sub-consulta(s) planificada(s)",
                f"Destino: {target_lbl}",
                state="active", badge=f"{total_sub} rama(s)",
            )
            if exp_steps:
                n3 = _svg_node(
                    592, 26, "03", "Agente Documental",
                    f"{len(exp_steps)} búsqueda(s) · {n_exp_unique} citas",
                    "Complementó resumen global" if fb_steps else _format_filter_short(exp_steps),
                    state="active", badge=f"{n_exp_unique} citas",
                )
            else:
                n3 = _svg_node(
                    592, 26, "03", "Agente Documental",
                    "No requerido (consulta global)",
                    "Paso omitido",
                )
            if glb_steps:
                n4 = _svg_node(
                    592, 238, "04", "Agente Portafolio Global",
                    "Resumen consolidado (91 proyectos)",
                    "Pidió detalle documental" if fb_steps else "Lectura directa del portafolio",
                    state="active", badge=f"{glb_time:.2f}s",
                )
            else:
                n4 = _svg_node(
                    592, 238, "04", "Agente Portafolio Global",
                    "No requerido (consulta documental)",
                    "Paso omitido",
                )
            n5 = _svg_node(
                876, 26, "05", "Síntesis",
                f"Integró {total_sub} ramas con gpt-4o" if total_sub > 1 else "Respuesta directa (1 rama)",
                f"{n_total_sources} fuente(s) única(s)",
                state="active", badge="gpt-4o" if total_sub > 1 else "Directa",
            )

            audit_status = str(ver_step.get("audit_status") or "").strip().lower() if ver_step else ""
            vt = float(ver_step.get("time_seconds", 0.0)) if ver_step else 0.0
            if audit_status == "corregido":
                n6 = _svg_node(
                    876, 238, "06", "Agente QA",
                    "Ajustó borrador antes de mostrarlo",
                    "Auditoría de síntesis multi-rama",
                    state="corrected", badge=f"{vt:.2f}s",
                )
                qa_color, qa_bg, qa_fg, qa_stroke = "#4f46e5", "#eef2ff", "#3730a3", "#a5b4fc"
                qa_label = "↩ QA ajustó la síntesis"
            elif audit_status == "verificado":
                n6 = _svg_node(
                    876, 238, "06", "Agente QA",
                    "Validó cifras y actores entre ramas",
                    "Auditoría de síntesis multi-rama",
                    state="verified", badge=f"{vt:.2f}s",
                )
                qa_color, qa_bg, qa_fg, qa_stroke = "#16a34a", "#f0fdf4", "#166534", "#86efac"
                qa_label = "✓ QA validó la síntesis"
            elif audit_status == "omitido":
                n6 = _svg_node(
                    876, 238, "06", "Agente QA",
                    "Omitido en consulta de 1 rama",
                    "Solo limpieza de estilo",
                    badge="Omitido",
                )
                qa_color, qa_bg, qa_fg, qa_stroke = "#94a3b8", "#f8fafc", "#64748b", "#cbd5e1"
                qa_label = "omitido en 1 rama (directa)"
            else:
                n6 = _svg_node(
                    876, 238, "06", "Agente QA",
                    "Sin auditoría registrada en este turno",
                    "Finalizado",
                )

            c_01_02 = "#2563eb"
            c_02_03 = "#2563eb" if direct_exp_steps else "#cbd5e1"
            c_02_04 = "#2563eb" if glb_steps else "#cbd5e1"
            c_03_05 = "#2563eb" if exp_steps else "#cbd5e1"
            c_04_05 = "#2563eb" if glb_steps else "#cbd5e1"
            c_05_06 = "#2563eb" if audit_status in ("corregido", "verificado") else "#cbd5e1"
            if was_rewritten:
                mem_color, mem_bg, mem_fg, mem_stroke = "#2563eb", "#eff6ff", "#1e3a8a", "#93c5fd"
            else:
                mem_color, mem_bg, mem_fg, mem_stroke = "#94a3b8", "#f8fafc", "#64748b", "#cbd5e1"
            if fb_steps:
                fb_color, fb_bg, fb_fg, fb_stroke = "#d97706", "#fffbeb", "#92400e", "#fcd34d"
            else:
                fb_color, fb_bg, fb_fg, fb_stroke = "#94a3b8", "#f8fafc", "#64748b", "#cbd5e1"

        nodes = [n1, n2, n3, n4, n5, n6]

    connectors = [
        # 01 -> 02
        f'<line x1="264" y1="188" x2="300" y2="188" stroke="{c_01_02}" stroke-width="2.6" stroke-linecap="round"{dash_01_02}/>',
        f'<polygon points="299,182 299,194 308,188" fill="{c_01_02}"/>',
        blocked_stop,
        # Self-loop memoria sobre 01
        f'<path d="M 112 132 C 112 104 176 104 176 125" fill="none" stroke="{mem_color}" stroke-width="1.8" stroke-dasharray="4 3"/>',
        f'<polygon points="171,124 181,124 176,132" fill="{mem_color}"/>',
        f'<rect x="60" y="82" width="168" height="20" rx="10" fill="{mem_bg}" stroke="{mem_stroke}" stroke-width="1"/>',
        f'<text x="144" y="95" text-anchor="middle" font-family="Plus Jakarta Sans, sans-serif" font-size="9.5" font-weight="600" fill="{mem_fg}">↩ memoria (máx. {MAX_HISTORY_TURNS})</text>',
        # 02 -> 03 (rama documental)
        f'<path d="M 548 172 L 562 172 Q 570 172 570 164 L 570 90 Q 570 82 578 82 L 584 82" fill="none" stroke="{c_02_03}" stroke-width="2.4" stroke-linecap="round"/>',
        f'<polygon points="583,76 583,88 592,82" fill="{c_02_03}"/>',
        # 02 -> 04 (rama global)
        f'<path d="M 548 204 L 562 204 Q 570 204 570 212 L 570 286 Q 570 294 578 294 L 584 294" fill="none" stroke="{c_02_04}" stroke-width="2.4" stroke-linecap="round"/>',
        f'<polygon points="583,288 583,300 592,294" fill="{c_02_04}"/>',
        # Feedback vertical 04 -> 03
        f'<line x1="712" y1="238" x2="712" y2="147" stroke="{fb_color}" stroke-width="2" stroke-dasharray="4 3"/>',
        f'<polygon points="706,148 718,148 712,138" fill="{fb_color}"/>',
        f'<rect x="632" y="177" width="160" height="22" rx="11" fill="{fb_bg}" stroke="{fb_stroke}" stroke-width="1"/>',
        f'<text x="712" y="191" text-anchor="middle" font-family="Plus Jakarta Sans, sans-serif" font-size="9.5" font-weight="600" fill="{fb_fg}">↩ si falta detalle</text>',
        # 03 -> 05
        f'<line x1="832" y1="82" x2="868" y2="82" stroke="{c_03_05}" stroke-width="2.4" stroke-linecap="round"/>',
        f'<polygon points="867,76 867,88 876,82" fill="{c_03_05}"/>',
        # 04 -> 05 (convergencia)
        f'<path d="M 832 294 L 846 294 Q 854 294 854 286 L 854 116 Q 854 108 862 108 L 868 108" fill="none" stroke="{c_04_05}" stroke-width="2.4" stroke-linecap="round"/>',
        f'<polygon points="867,102 867,114 876,108" fill="{c_04_05}"/>',
        # 05 -> 06
        f'<line x1="946" y1="138" x2="946" y2="229" stroke="{c_05_06}" stroke-width="2.4" stroke-linecap="round"/>',
        f'<polygon points="940,228 952,228 946,238" fill="{c_05_06}"/>',
        # Feedback vertical 06 -> 05 (Agente QA)
        f'<line x1="1046" y1="238" x2="1046" y2="147" stroke="{qa_color}" stroke-width="2" stroke-dasharray="5 3"/>',
        f'<polygon points="1040,148 1052,148 1046,138" fill="{qa_color}"/>',
        # Píldora QA dibujada sobre los trazos para legibilidad limpia
        f'<rect x="890" y="177" width="212" height="22" rx="11" fill="{qa_bg}" stroke="{qa_stroke}" stroke-width="1.1"/>',
        f'<text x="996" y="191" text-anchor="middle" font-family="Plus Jakarta Sans, sans-serif" font-size="9.5" font-weight="600" fill="{qa_fg}">{html.escape(qa_label, quote=True)}</text>',
    ]
    return (
        '<svg viewBox="0 0 1140 376" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Flujo RAG agéntico de 6 bloques con agentes especializados y lazos de retroalimentación">'
        + "".join(connectors)
        + "".join(nodes)
        + "</svg>"
    )


def _build_pipeline_hotspots(last_turn: Optional[Dict[str, Any]], memory_used: int) -> str:
    """Genera los 6 overlays interactivos hover/focus con telemetría en vivo alineados al viewBox 1140x376."""
    esc = lambda val: html.escape(str(val), quote=True)

    static_notes = [
        f"Memoria activa: {memory_used}/{MAX_HISTORY_TURNS} turnos · catálogo dinámico de 91 proyectos.",
        "Clasifica cada sub-consulta hacia Documental, Portafolio Global o ambos en paralelo.",
        "149.341 fragmentos en LanceDB · pre-filtro + Híbrido (Vector + BM25 RRF) + RankGPT.",
        "Resumen consolidado de los 91 megaproyectos (conteos, rankings, inversiones y porcentajes).",
        "Usa gpt-4o cuando integra 2+ ramas; devuelve paso directo con citas en consultas de 1 rama.",
        "En consultas de 2+ ramas audita la síntesis frente a los insumos y limpia jerga interna.",
    ]

    live_boxes: List[Optional[str]] = [None] * 6

    if last_turn:
        steps: List[Dict[str, Any]] = last_turn.get("steps") or []
        is_blocked = bool(last_turn.get("blocked", False))
        orig_q = str(last_turn.get("user_query") or "").strip()
        orig_short = orig_q[:95] + ("…" if len(orig_q) > 95 else "")
        rewritten = str(last_turn.get("standalone_query") or orig_q).strip()
        rew_short = rewritten[:95] + ("…" if len(rewritten) > 95 else "")
        was_rewritten = not is_blocked and rewritten.lower() != orig_q.lower()

        exp_steps = [s for s in steps if s.get("agent") == "Expedientes"]
        glb_steps = [s for s in steps if s.get("agent") == "ReporteConsolidado"]
        sub_steps = [s for s in steps if s.get("agent") in ("Expedientes", "ReporteConsolidado")]
        guard_step = next((s for s in steps if s.get("agent") == "Guardrail"), None)
        ver_step = next((s for s in steps if s.get("agent") == "Verificador"), None)

        def _live_box(inner: str, badge_html: str = "") -> str:
            return (
                '<div class="tip-live-box">'
                f'<p class="tip-live-title"><span>EN VIVO · ÚLTIMO TURNO</span>{badge_html}</p>'
                f'{inner}'
                '</div>'
            )

        # 01 · Guardrails & Memoria
        if is_blocked:
            reason = str(last_turn.get("block_reason") or "fuera_de_tema")
            gt = float(guard_step.get("time_seconds", 0.0)) if guard_step else 0.0
            t_lbl = f" · {gt:.2f}s" if gt > 0 else ""
            live_boxes[0] = _live_box(
                f'<p class="tip-live-text"><b>Original:</b> «{esc(orig_short)}»<br>Motivo: <b>{esc(reason)}</b>{t_lbl}. No incorporada a memoria.</p>',
                '<span class="tip-live-tag tag-amber">BLOQUEADA</span>',
            )
        else:
            mem_line = f'Reescrita → «{esc(rew_short)}»' if was_rewritten else f"Consulta autónoma (turno {memory_used}/{MAX_HISTORY_TURNS})."
            live_boxes[0] = _live_box(
                f'<p class="tip-live-text"><b>Original:</b> «{esc(orig_short)}»<br>{mem_line}</p>',
                '<span class="tip-live-tag tag-green">APROBADA</span>',
            )

        # 02 · Orquestador
        if is_blocked:
            live_boxes[1] = _live_box(
                '<p class="tip-live-text">Omitido: la consulta fue detenida por el guardrail.</p>'
            )
        elif sub_steps:
            items = []
            for st_item in sub_steps[:4]:
                is_fb = bool(st_item.get("feedback_from"))
                is_doc = st_item.get("agent") == "Expedientes"
                if is_fb:
                    tag_cls, tag_lbl = "tip-live-tag tag-amber", "↩ Complemento Documental"
                elif is_doc:
                    tag_cls, tag_lbl = "tip-live-tag", "Documental"
                else:
                    tag_cls, tag_lbl = "tip-live-tag tag-indigo", "Portafolio Global"
                sq_txt = str(st_item.get("query") or "").strip()
                sq_short = sq_txt[:95] + ("…" if len(sq_txt) > 95 else "")
                items.append(f'<li><span class="{tag_cls}">{tag_lbl}</span>{esc(sq_short)}</li>')
            extra_sub = f'<p class="tip-live-text" style="margin-top:4px;color:#94a3b8;">(+{len(sub_steps) - 4} rama(s) adicional(es))</p>' if len(sub_steps) > 4 else ""
            live_boxes[1] = _live_box(
                f'<ol class="tip-live-list">{"".join(items)}</ol>{extra_sub}',
                f'<span class="tip-live-tag">{len(sub_steps)} rama(s)</span>',
            )
        else:
            live_boxes[1] = _live_box(
                '<p class="tip-live-text">Sin sub-consultas registradas en este turno.</p>'
            )

        # 03 · Agente Documental
        if is_blocked:
            live_boxes[2] = _live_box(
                '<p class="tip-live-text">Omitido: la consulta fue bloqueada.</p>'
            )
        elif exp_steps:
            doc_time = sum(float(s.get("time_seconds", 0.0)) for s in exp_steps)
            filters: List[str] = []
            for s in exp_steps:
                fu = str(s.get("filter_used") or "").strip()
                if fu and fu not in filters:
                    filters.append(fu)
            f_disp = "; ".join(f[:70] + ("…" if len(f) > 70 else "") for f in filters[:2]) if filters else "Búsqueda abierta (sin restricción de proyecto)"
            fb_count = sum(1 for s in exp_steps if s.get("feedback_from"))
            fb_line = f'<br><span class="tip-live-tag tag-amber">↩ {fb_count} complemento(s) pedido(s) por Global</span>' if fb_count else ""
            ranked_unique = _dedupe_sources([src for s in exp_steps for src in (s.get("sources") or [])])
            chunks_html = ""
            if ranked_unique:
                li_chunks = []
                for ch in ranked_unique[:3]:
                    doc_s = str(ch.get("doc") or "Documento").strip()
                    doc_short = doc_s[:48] + ("…" if len(doc_s) > 48 else "")
                    meta_s = str(ch.get("rca") or ch.get("estado") or ch.get("seccion") or "").strip()
                    if meta_s.startswith("Parte ") or meta_s.upper() == "N/A":
                        meta_s = ""
                    meta_part = f" · {esc(meta_s)}" if meta_s else ""
                    li_chunks.append(f'<li>{esc(doc_short)}{meta_part}</li>')
                more_ch = f'<p class="tip-live-text" style="margin-top:3px;color:#94a3b8;">(+{len(ranked_unique) - 3} más)</p>' if len(ranked_unique) > 3 else ""
                chunks_html = f'<ul class="tip-live-list" style="margin-top:4px;">{"".join(li_chunks)}</ul>{more_ch}'
            live_boxes[2] = _live_box(
                f'<p class="tip-live-text"><b>Pre-filtro:</b> {esc(f_disp)}<br><b>Ejecución:</b> {len(exp_steps)} búsqueda(s) · {doc_time:.2f}s{fb_line}</p>{chunks_html}',
                f'<span class="tip-live-tag">{len(ranked_unique)} citas</span>',
            )
        else:
            live_boxes[2] = _live_box(
                '<p class="tip-live-text">No requerido en este turno (resuelto por Agente Global).</p>'
            )

        # 04 · Agente Portafolio Global
        if is_blocked:
            live_boxes[3] = _live_box(
                '<p class="tip-live-text">Omitido: la consulta fue bloqueada.</p>'
            )
        elif glb_steps:
            glb_time = sum(float(s.get("time_seconds", 0.0)) for s in glb_steps)
            fb_count = sum(1 for s in exp_steps if s.get("feedback_from"))
            li_glb = []
            for gs in glb_steps[:3]:
                gq = str(gs.get("query") or "").strip()
                gq_short = gq[:90] + ("…" if len(gq) > 90 else "")
                li_glb.append(f'<li>{esc(gq_short)}</li>')
            fb_note = f'<p class="tip-live-text" style="margin-top:4px;"><span class="tip-live-tag tag-amber">↩ Pidió detalle al Agente Documental ({fb_count})</span></p>' if fb_count else ""
            live_boxes[3] = _live_box(
                f'<ul class="tip-live-list">{"".join(li_glb)}</ul>{fb_note}',
                f'<span class="tip-live-tag tag-indigo">{glb_time:.2f}s</span>',
            )
        else:
            live_boxes[3] = _live_box(
                '<p class="tip-live-text">No requerido en este turno (resuelto por Agente Documental).</p>'
            )

        # 05 · Síntesis
        if is_blocked:
            live_boxes[4] = _live_box(
                '<p class="tip-live-text">Omitido: se retornó aviso de ámbito directamente.</p>'
            )
        else:
            engine = "gpt-4o (síntesis multi-insumo)" if len(sub_steps) > 1 else "gpt-4o-mini (paso directo)"
            all_sources = _dedupe_sources(last_turn.get("sources") or [])
            src_names = []
            for src in all_sources[:2]:
                ds = str(src.get("doc") or "Documento").strip()
                src_names.append(esc(ds[:44] + ("…" if len(ds) > 44 else "")))
            src_line = f"<br><b>Fuentes ({len(all_sources)} únicas):</b> " + "; ".join(src_names) if src_names else f"<br><b>Fuentes:</b> {len(all_sources)}"
            rag_ans = str(last_turn.get("rag_answer") or "")
            word_count = len(rag_ans.split())
            total_t = sum(float(s.get("time_seconds", 0.0)) for s in [*sub_steps, *([ver_step] if ver_step else [])])
            live_boxes[4] = _live_box(
                f'<p class="tip-live-text"><b>Motor:</b> {esc(engine)}{src_line}<br><b>Extensión:</b> ~{word_count} palabras · <b>Tiempo pasos:</b> {total_t:.2f}s</p>',
                f'<span class="tip-live-tag">{len(all_sources)} citas</span>',
            )

        # 06 · Agente QA
        if is_blocked:
            live_boxes[5] = _live_box(
                '<p class="tip-live-text">Omitido: la consulta no llegó a síntesis ni auditoría.</p>'
            )
        elif ver_step:
            audit_status = str(ver_step.get("audit_status") or "verificado").strip().lower()
            vt = float(ver_step.get("time_seconds", 0.0))
            ver_summary = str(ver_step.get("answer") or "Validación aplicada.").strip()
            if audit_status == "corregido":
                live_boxes[5] = _live_box(
                    f'<p class="tip-live-text">Borrador ajustado antes de mostrar: {esc(ver_summary)}</p>',
                    f'<span class="tip-live-tag tag-indigo">AJUSTADO · {vt:.2f}s</span>',
                )
            elif audit_status == "omitido":
                live_boxes[5] = _live_box(
                    '<p class="tip-live-text">Consulta directa de 1 rama: sin llamada extra de QA, solo limpieza de estilo.</p>',
                    '<span class="tip-live-tag">OMITIDO (1 RAMA)</span>',
                )
            else:
                live_boxes[5] = _live_box(
                    f'<p class="tip-live-text">{esc(ver_summary)}</p>',
                    f'<span class="tip-live-tag tag-green">VALIDADO · {vt:.2f}s</span>',
                )
        else:
            live_boxes[5] = _live_box(
                '<p class="tip-live-text">Sin reporte QA registrado en este turno.</p>'
            )

    specs = [
        (
            "2.1053%", "35.1064%", "tip-down", "tip-align-left",
            "01 · Guardrails & Memoria",
            "Valida que la consulta pertenezca al ámbito minero y ambiental usando el catálogo real de 91 proyectos, frena prompt injections y reescribe preguntas de seguimiento con la memoria reciente.",
        ),
        (
            "27.0175%", "35.1064%", "tip-down", "tip-align-center",
            "02 · Orquestador",
            "Analiza si la pregunta es puntual, global o compuesta, la descompone en sub-consultas paralelas y decide qué agente especialista debe responder cada rama.",
        ),
        (
            "51.9298%", "6.9149%", "tip-down", "tip-align-center",
            "03 · Agente Documental",
            "Aplica pre-filtro por proyecto, región o estado (protegiendo proyectos Interregional), ejecuta búsqueda híbrida (Vector exacto + BM25 en español con RRF) sobre 149.341 fragmentos, aplica RankGPT y adjunta el documento oficial con su extracto.",
        ),
        (
            "51.9298%", "63.2979%", "tip-up", "tip-align-center",
            "04 · Agente Portafolio Global",
            "Responde conteos, rankings, inversiones y porcentajes transversales usando el resumen consolidado de los 91 proyectos. Si detecta falta de detalle, solicita apoyo al Agente Documental.",
        ),
        (
            "76.8421%", "6.9149%", "tip-down", "tip-align-right",
            "05 · Síntesis",
            "Integra las respuestas paralelas de los agentes especialistas en un texto ejecutivo claro con citas deduplicadas y atribuciones exactas (PAC vs autoridad vs titular).",
        ),
        (
            "76.8421%", "63.2979%", "tip-up", "tip-align-right",
            "06 · Agente QA",
            "Se ejecuta solo cuando se combinan 2 o más ramas para revisar que el borrador final no distorsione cifras, fechas ni actores respecto de los insumos recibidos. En consultas de 1 rama omite la llamada extra.",
        ),
    ]

    hotspots = []
    for idx, (left, top, v_cls, h_cls, head, body) in enumerate(specs):
        detail_html = live_boxes[idx] if live_boxes[idx] is not None else f'<p class="tip-tech">{esc(static_notes[idx])}</p>'
        hotspots.append(
            f'<div class="svg-hotspot" tabindex="0" aria-label="{esc(head)}" '
            f'style="left:{left};top:{top};width:21.0526%;height:29.7872%;">'
            f'<div class="flow-tip {v_cls} {h_cls}">'
            f'<p class="tip-head">{esc(head)}</p>'
            f'<p class="tip-body">{esc(body)}</p>'
            f'{detail_html}'
            '</div></div>'
        )
    return "".join(hotspots)


def _render_pipeline_steps(last_turn: Optional[Dict[str, Any]], memory_used: int) -> None:
    """Renderiza el diagrama SVG de 6 agentes conectados con tooltips hover y traza en vivo."""
    svg = _build_pipeline_svg(last_turn, memory_used)
    hotspots = _build_pipeline_hotspots(last_turn, memory_used)
    title = (
        "Flujo RAG Agéntico — recorrido del último turno"
        if last_turn
        else "Flujo RAG Agéntico — cómo colaboran los agentes"
    )
    legend = (
        "Pasa el cursor sobre cada bloque para inspeccionar detalles · flechas resaltadas según el último turno"
        if last_turn
        else "Pasa el cursor sobre cada bloque para ver qué hace · envía una consulta para ver la ruta en vivo"
    )

    trace_html = ""
    if last_turn:
        steps: List[Dict[str, Any]] = last_turn.get("steps") or []
        is_blocked = bool(last_turn.get("blocked", False))
        chips: List[str] = []
        rewritten = str(last_turn.get("standalone_query") or last_turn.get("user_query") or "")
        if not is_blocked and rewritten.strip().lower() != str(last_turn.get("user_query") or "").strip().lower():
            chips.append(f'<span class="trace-chip chip-blue"><b>Memoria reescrita:</b> {html.escape(rewritten[:95])}</span>')
        if is_blocked:
            reason = html.escape(str(last_turn.get("block_reason") or "fuera_de_tema"))
            chips.append(f'<span class="trace-chip chip-amber"><b>Guardrail activado:</b> {reason}</span>')
        else:
            exp_steps = [s for s in steps if s.get("agent") == "Expedientes"]
            filters = [str(s.get("filter_used")) for s in exp_steps if s.get("filter_used")]
            if filters:
                chips.append(f'<span class="trace-chip chip-blue"><b>Filtro:</b> {html.escape(filters[0][:85])}</span>')
            fb_steps = [s for s in exp_steps if s.get("feedback_from")]
            if fb_steps:
                chips.append(f'<span class="trace-chip chip-amber"><b>Retroalimentación:</b> {len(fb_steps)} consulta(s) complementada(s) en documentos</span>')
            exp_sources = _dedupe_sources([src for s in exp_steps for src in (s.get("sources") or [])])
            for src in exp_sources[:2]:
                doc_lbl = html.escape(str(src.get("doc") or "Documento")[:56])
                rca_raw = str(src.get("rca") or src.get("estado") or "").strip()
                rca_chip = f" · {html.escape(rca_raw)}" if rca_raw else ""
                chips.append(f'<span class="trace-chip"><b>Fuente:</b> {doc_lbl}{rca_chip}</span>')
            ver_step = next((s for s in steps if s.get("agent") == "Verificador"), None)
            if ver_step:
                audit_status = str(ver_step.get("audit_status") or "verificado").strip().lower()
                if audit_status == "omitido":
                    chips.append('<span class="trace-chip"><b>Agente QA:</b> omitido en consulta de 1 rama</span>')
                elif audit_status == "corregido":
                    chips.append(f'<span class="trace-chip chip-indigo"><b>Agente QA (ajustado):</b> {html.escape(str(ver_step.get("answer") or ""))}</span>')
                else:
                    chips.append(f'<span class="trace-chip chip-green"><b>Agente QA (validado):</b> {html.escape(str(ver_step.get("answer") or ""))}</span>')
        if chips:
            trace_html = f'<div class="trace-row">{"".join(chips)}</div>'

    panel_html = (
        '<div class="flow-panel">'
        f'<div class="flow-label"><span>{html.escape(title)}</span><span class="flow-legend">{html.escape(legend)}</span></div>'
        f'<div class="flow-svg-wrap"><div class="flow-stage">{svg}{hotspots}</div></div>'
        f'{trace_html}'
        '</div>'
    )
    st.markdown(panel_html, unsafe_allow_html=True)


# ── Header compacto (directo al grano para audiencia pública) ────────────────

st.markdown("""
<div class="mockup-header">
  <div>
    <p class="mockup-title">RAG Agéntico — Análisis de Documentos Ambientales de Minería en Chile</p>
    <p class="mockup-sub">Auditoría en lenguaje natural sobre 91 megaproyectos mineros · 149.341 fragmentos de documentos oficiales (SEIA)</p>
  </div>
  <div style="display:flex; flex-direction:column; align-items:flex-end; gap:5px; flex-shrink:0;">
    <span class="mockup-badge">Portafolio · Fernando Barrera G.</span>
    <span style="font-size:10px; color:#6b7280;">Data Scientist &nbsp;·&nbsp; LLM Engineer &nbsp;·&nbsp; RAG Specialist</span>
    <a href="mailto:barrera.fdo@outlook.com" style="font-size:10px; color:#2563eb; text-decoration:none;">barrera.fdo@outlook.com</a>
  </div>
</div>
""", unsafe_allow_html=True)

st.markdown("""
<div class="how-strip">
  <p class="how-text">
    <b>¿Qué problema resuelve?</b> Los documentos ambientales de proyectos mineros en Chile reúnen miles de páginas técnicas difíciles de revisar manualmente.
    Este sistema coordina agentes especializados sobre dos fuentes complementarias: <b>búsqueda híbrida (semántica + léxica BM25) filtrada por proyecto, región o estado</b> sobre fragmentos reales de cada documento y un <b>resumen consolidado del portafolio completo</b> (91 proyectos). A la izquierda (<b>SIN RAG</b>) ves cómo responde el mismo modelo sin documentos; a la derecha (<b>CON RAG</b>), la respuesta con citas oficiales desplegables y auditoría QA cuando se integran múltiples fuentes.
  </p>
  <div class="mini-flow">
    <div class="mini-step" tabindex="0">
      <span class="mini-step-num">1</span>
      <span><b>Guardrails &amp; Memoria</b><span class="mini-step-sub">Valida ámbito y contexto (5 turnos)</span></span>
      <div class="mini-tip tip-align-left"><p class="tip-head">1 · Guardrails &amp; Memoria</p><p class="tip-body">Valida el dominio con el catálogo de 91 proyectos y reescribe preguntas de seguimiento usando hasta 5 turnos previos.</p></div>
    </div>
    <span class="mini-arrow">→</span>
    <div class="mini-step" tabindex="0">
      <span class="mini-step-num">2</span>
      <span><b>Orquestador</b><span class="mini-step-sub">Enruta y divide en sub-consultas</span></span>
      <div class="mini-tip tip-align-center"><p class="tip-head">2 · Orquestador</p><p class="tip-body">Determina si la consulta va al Agente Documental, al Agente Portafolio Global o a ambos en paralelo.</p></div>
    </div>
    <span class="mini-arrow">→</span>
    <div class="mini-step" tabindex="0">
      <span class="mini-step-num">3</span>
      <span><b>Documental / Global</b><span class="mini-step-sub">Híbrido (Vector+BM25) o resumen 91 proy.</span></span>
      <div class="mini-tip tip-align-center"><p class="tip-head">3 · Agentes Especialistas</p><p class="tip-body">Combina búsqueda vectorial exacta + BM25 con fusión RRF y RankGPT sobre 149.341 fragmentos, o consulta el resumen consolidado de los 91 proyectos.</p></div>
    </div>
    <span class="mini-arrow">→</span>
    <div class="mini-step" tabindex="0">
      <span class="mini-step-num">4</span>
      <span><b>Síntesis &amp; QA</b><span class="mini-step-sub">Integra citas y audita en 2+ ramas</span></span>
      <div class="mini-tip tip-align-right"><p class="tip-head">4 · Síntesis &amp; Agente QA</p><p class="tip-body">Redacta con citas deduplicadas y atribuciones exactas; en consultas de 2+ ramas ejecuta auditoría QA sobre la síntesis.</p></div>
    </div>
  </div>
</div>
""", unsafe_allow_html=True)


# ── Pestañas ─────────────────────────────────────────────────────────────────

tab_rag, tab_eval = st.tabs([":material/smart_toy: RAG Agéntico", ":material/analytics: Evaluación"])

# ==============================================================================
# TAB 1: RAG AGÉNTICO (ejecución en vivo + SIN RAG vs CON RAG + flujo 01–08)
# ==============================================================================
with tab_rag:
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []
    if "custom_query_input" not in st.session_state:
        st.session_state.custom_query_input = ""
    if st.session_state.pop("clear_custom_input", False):
        st.session_state.custom_query_input = ""

    # Estado de memoria (5 preguntas)
    valid_turns_count = sum(1 for t in st.session_state.chat_history if not t.get("blocked"))
    memory_used = min(valid_turns_count, MAX_HISTORY_TURNS)
    remaining_questions = max(MAX_HISTORY_TURNS - valid_turns_count, 0)
    memory_exhausted = remaining_questions == 0

    profile_options = [f"{p['emoji']} {p['nombre']}" for p in personas]

    col_presets, col_custom = st.columns([1.22, 1.0], gap="medium")

    with col_presets:
        with st.container(key="presets_card"):
            st.markdown('<p class="query-box-label"><span class="step-pill-badge">Paso 1</span> Selecciona una consulta de contingencia o ejemplo</p>', unsafe_allow_html=True)
            selected_profile = st.segmented_control(
                label="Perfil de consulta",
                options=profile_options,
                default=profile_options[0],
                key="profile_selector",
                disabled=memory_exhausted,
                label_visibility="collapsed",
            )
            active_profile_label = selected_profile or profile_options[0]
            active_persona = next(
                p for p in personas if f"{p['emoji']} {p['nombre']}" == active_profile_label
            )
            profile_questions = [item["q"] for item in active_persona["preguntas"]]
            profile_idx = profile_options.index(active_profile_label)
            selected_q = st.selectbox(
                label="Preguntas del perfil seleccionado",
                options=profile_questions,
                index=0,
                key=f"preset_select_{profile_idx}",
                disabled=memory_exhausted,
                label_visibility="collapsed",
            )
            preset_clicked = st.button(
                "Paso 2 · Ejecutar consulta seleccionada",
                icon=":material/play_arrow:",
                type="primary",
                width="stretch",
                disabled=memory_exhausted,
                key="preset_run_btn",
            )

    with col_custom:
        with st.form("custom_query_form", clear_on_submit=False):
            st.markdown('<p class="query-box-label"><span class="step-pill-badge step-pill-secondary">O escribe</span> Tu propia pregunta libre</p>', unsafe_allow_html=True)
            custom_q = st.text_input(
                label="Escribe tu pregunta sobre el SEIA:",
                key="custom_query_input",
                placeholder=(
                    f"Límite de {MAX_HISTORY_TURNS}/{MAX_HISTORY_TURNS} preguntas — inicia nueva sesión abajo"
                    if memory_exhausted
                    else "Ej: ¿Qué alertas previas hubo en Los Bronces?"
                ),
                icon=":material/search:",
                disabled=memory_exhausted,
                label_visibility="collapsed",
            )
            custom_clicked = st.form_submit_button(
                "Paso 2 · Consultar mi pregunta",
                icon=":material/send:",
                width="stretch",
                disabled=memory_exhausted,
            )

    submitted_query: Optional[str] = None
    submitted_from_custom = False
    if preset_clicked and not memory_exhausted and selected_q:
        submitted_query = selected_q.strip()
    elif custom_clicked and not memory_exhausted and (custom_q or "").strip():
        submitted_query = (custom_q or "").strip()
        submitted_from_custom = True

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

        with st.status("Analizando documentos oficiales del SEIA...", expanded=True) as run_status:
            # 1. Ejecutar Guardrails + Memoria + Recuperación Híbrida + Retroalimentación + QA
            try:
                rag_answer, steps = agent.query(
                    clean_query,
                    chat_history=rag_memory_messages,
                    status_callback=st.write,
                )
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
                    sources = _dedupe_sources(sources)
                    if not sources and any(s.get("agent") == "ReporteConsolidado" for s in steps):
                        sources.append({
                            "doc": "Reporte Consolidado del Portafolio del SEIA",
                            "doc_title": "Reporte Consolidado del Portafolio del SEIA",
                            "proyecto_nombre": "Portafolio completo (91 megaproyectos)",
                            "titular": "Evaluaciones SEIA 1997 – ene 2024",
                            "proyecto": "Multi-Proyecto (91 megaproyectos)",
                            "rca": "91 proyectos",
                            "estado": "",
                            "region": "Nacional",
                            "seccion": "91 proyectos · Consolidado",
                            "snippet": (
                                "Síntesis agregada de inversiones, estados de calificación, regiones, comunas "
                                "y titulares de los 91 megaproyectos mineros evaluados en el SEIA entre 1997 y enero de 2024."
                            ),
                            "snippets": [
                                "Síntesis agregada de inversiones, estados de calificación, regiones, comunas "
                                "y titulares de los 91 megaproyectos mineros evaluados en el SEIA entre 1997 y enero de 2024."
                            ],
                            "score": "N/A",
                        })
            except Exception as exc:
                rag_answer = f"Error ejecutando la consulta: {exc}"

            # 2. Llamar al modelo base SIN RAG solo si pasó los guardrails
            if blocked:
                norag_answer = (
                    "🛡️ Consulta bloqueada por Guardrails de dominio SEIA. "
                    "No se envió al modelo base para mantener el chat enfocado en expedientes mineros y evaluación ambiental de Chile."
                )
                norag_flag = "Guardrail activado: consulta fuera de ámbito o intento de manipulación."
            else:
                st.write("Generando respuesta comparativa sin acceso a documentos...")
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
                    norag_flag = "Respuesta generada sin acceso a documentos reales. Puede alucinar datos, fechas o cifras."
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

    # ── Renderizado de paneles comparativos SIN RAG vs CON RAG ──
    if memory_exhausted:
        mem_pill_cls = "mem-pill-full"
        mem_pill_txt = f"Memoria {memory_used}/{MAX_HISTORY_TURNS} · límite"
    elif remaining_questions == 1:
        mem_pill_cls = "mem-pill-warn"
        mem_pill_txt = f"Memoria {memory_used}/{MAX_HISTORY_TURNS} · última"
    else:
        mem_pill_cls = ""
        mem_pill_txt = f"Memoria {memory_used}/{MAX_HISTORY_TURNS}"
    mem_pill_html = (
        f'<span class="mem-header-pill {mem_pill_cls}" '
        f'title="Memoria contextual de hasta {MAX_HISTORY_TURNS} preguntas por sesión">'
        f'{mem_pill_txt}</span>'
    )

    if st.session_state.chat_history:
        col_info, col_reset = st.columns([4.6, 1.1], vertical_alignment="center")
        with col_info:
            if memory_exhausted:
                st.caption(f"🔒 Límite de {MAX_HISTORY_TURNS} preguntas alcanzado — inicia una nueva sesión para seguir consultando.")
            elif "los bronces" in (st.session_state.chat_history[-1].get("user_query") or "").lower():
                st.caption(
                    "📌 Alcance histórico: los fragmentos indexados de Los Bronces corresponden al expediente SEIA hasta enero de 2024 (RCA N° 1036, 1.489 fragmentos) para auditar alertas previas a la contingencia de nov–dic 2026."
                )
        with col_reset:
            if st.button(
                "Nueva sesión" if memory_exhausted else "Reiniciar chat",
                icon=":material/refresh:" if memory_exhausted else ":material/delete:",
                type="primary" if memory_exhausted else "secondary",
                width="stretch",
                key="reset_chat_btn",
            ):
                st.session_state.chat_history = []
                st.session_state.clear_custom_input = True
                st.rerun()
        col_norag, col_rag = st.columns(2)
        norag_turns_html = ""
        rag_turns_html = ""

        for idx_turn, turn in enumerate(st.session_state.chat_history, start=1):
            u_html = format_chat_html(turn["user_query"])
            nr_html = format_chat_html(turn["norag_answer"])
            rg_html = format_chat_html(turn["rag_answer"])
            is_blocked = bool(turn.get("blocked", False))

            flag_html = (
                f'<div class="hallucination-flag">{html.escape(turn["norag_flag"])}</div>'
                if turn.get("norag_flag")
                else ""
            )
            nr_cls = "msg-guardrail" if is_blocked else "msg-norag"
            norag_turns_html += (
                '<div class="chat-turn">'
                f'<div class="msg-user">#{idx_turn} · {u_html}</div>'
                f'<div class="{nr_cls}">{nr_html}</div>'
                f'{flag_html}'
                '</div>'
            )

            rewrite_html = ""
            if (
                not is_blocked
                and turn.get("standalone_query")
                and turn["standalone_query"].strip().lower() != turn["user_query"].strip().lower()
            ):
                rewrite_html = (
                    f'<div class="memory-rewrite-pill">🧠 Memoria aplicada → {html.escape(turn["standalone_query"])}</div>'
                )

            sources_html = ""
            if turn.get("sources"):
                cards = []
                for s in turn["sources"]:
                    raw_doc = str(s.get("doc", "Documento oficial SEIA")).strip()
                    doc_title = str(s.get("doc_title") or "").strip()
                    proy_name = str(s.get("proyecto_nombre") or "").strip()
                    if not doc_title:
                        if " — " in raw_doc:
                            doc_title, proy_fallback = raw_doc.split(" — ", 1)
                            proy_name = proy_name or proy_fallback.strip()
                        else:
                            doc_title = raw_doc
                    proy_span = f' <span class="source-proj">· {html.escape(proy_name)}</span>' if proy_name else ""

                    titular_s = str(s.get("titular") or s.get("proyecto") or "").strip()
                    region_s = str(s.get("region") or "").strip()
                    estado_s = str(s.get("estado") or "").strip()
                    meta_parts = [p for p in (titular_s, region_s, estado_s) if p]
                    if not meta_parts:
                        sec_fb = str(s.get("seccion") or "").strip()
                        if sec_fb and not sec_fb.startswith("Parte ") and sec_fb.upper() != "N/A":
                            meta_parts.append(sec_fb)
                    meta_txt = " · ".join(meta_parts) if meta_parts else "Documento oficial del SEIA"

                    rca_s = str(s.get("rca") or "").strip()
                    rca_badge = f'<span class="source-rca-badge">{html.escape(rca_s)}</span>' if rca_s else ""

                    snips: List[str] = []
                    if isinstance(s.get("snippets"), list):
                        snips = [str(x).strip() for x in s["snippets"] if str(x).strip()]
                    elif str(s.get("snippet") or "").strip():
                        snips = [str(s["snippet"]).strip()]

                    if snips:
                        exp_lbl = "Ver extracto ▾" if len(snips) == 1 else f"Ver {len(snips)} extractos ▾"
                        snips_html = "".join(
                            f'<div class="source-snippet-item">«{html.escape(sn)}»</div>'
                            for sn in snips
                        )
                        cards.append(
                            '<details class="source-card">'
                            '<summary class="source-summary">'
                            '<div style="display:flex; align-items:center; gap:7px; min-width:0;">'
                            '<span style="font-size:13px; flex-shrink:0;">📄</span>'
                            '<div style="min-width:0;">'
                            f'<p class="source-doc">{html.escape(doc_title)}{proy_span}</p>'
                            f'<p class="source-meta">{html.escape(meta_txt)}</p>'
                            '</div></div>'
                            f'<div class="source-badges">{rca_badge}<span class="source-expand-pill">{exp_lbl}</span></div>'
                            '</summary>'
                            f'<div class="source-snippet-wrap">{snips_html}</div>'
                            '</details>'
                        )
                    else:
                        cards.append(
                            '<div class="source-card">'
                            '<div style="display:flex; justify-content:space-between; align-items:center; gap:8px;">'
                            '<div style="display:flex; align-items:center; gap:7px; min-width:0;">'
                            '<span style="font-size:13px; flex-shrink:0;">📄</span>'
                            '<div style="min-width:0;">'
                            f'<p class="source-doc">{html.escape(doc_title)}{proy_span}</p>'
                            f'<p class="source-meta">{html.escape(meta_txt)}</p>'
                            '</div></div>'
                            f'<div class="source-badges">{rca_badge}</div>'
                            '</div></div>'
                        )
                sources_html = (
                    '<div class="sources-section">'
                    f'<p class="sources-label">Documentos Oficiales Citados ({len(cards)})</p>'
                    f'<div class="source-cards">{"".join(cards)}</div>'
                    '</div>'
                )

            rg_cls = "msg-guardrail" if is_blocked else "msg-rag"
            rag_turns_html += (
                '<div class="chat-turn">'
                f'<div class="msg-user">#{idx_turn} · {u_html}</div>'
                f'{rewrite_html}'
                f'<div class="{rg_cls}">{rg_html}</div>'
                f'{sources_html}'
                '</div>'
            )

        with col_norag:
            st.markdown(
                '<div class="compare-panel">'
                '<div class="panel-header panel-header-norag">'
                '<div class="panel-header-left">'
                '<span class="panel-badge badge-norag">SIN RAG</span>'
                '<span class="panel-header-label" style="color:#7f1d1d;">Modelo base (sin fuentes)</span>'
                '</div>'
                '<span class="panel-header-sub">Solo conocimiento general</span>'
                '</div>'
                f'<div class="panel-body">{norag_turns_html}</div>'
                '</div>',
                unsafe_allow_html=True,
            )

        with col_rag:
            st.markdown(
                '<div class="compare-panel">'
                '<div class="panel-header panel-header-rag">'
                '<div class="panel-header-left">'
                '<span class="panel-badge badge-rag">CON RAG</span>'
                '<span class="panel-header-label" style="color:#1e3a8a;">Agente RAG con documentos reales</span>'
                '</div>'
                f'<div class="panel-header-right"><span class="panel-header-sub">Verificado + citas trazables</span>{mem_pill_html}</div>'
                '</div>'
                f'<div class="panel-body">{rag_turns_html}</div>'
                '</div>',
                unsafe_allow_html=True,
            )

        _render_pipeline_steps(st.session_state.chat_history[-1], memory_used)
    else:
        col_norag, col_rag = st.columns(2)
        with col_norag:
            st.markdown(
                '<div class="compare-panel">'
                '<div class="panel-header panel-header-norag">'
                '<div class="panel-header-left">'
                '<span class="panel-badge badge-norag">SIN RAG</span>'
                '<span class="panel-header-label" style="color:#7f1d1d;">Modelo base (sin fuentes)</span>'
                '</div>'
                '<span class="panel-header-sub">Solo conocimiento general</span>'
                '</div>'
                '<div class="panel-body" style="justify-content:center; align-items:center; color:#9ca3af; font-size:11.5px; text-align:center;">'
                'Selecciona un caso de contingencia / ejemplo o escribe tu propia pregunta arriba para comparar en vivo'
                '</div></div>',
                unsafe_allow_html=True,
            )
        with col_rag:
            st.markdown(
                '<div class="compare-panel">'
                '<div class="panel-header panel-header-rag">'
                '<div class="panel-header-left">'
                '<span class="panel-badge badge-rag">CON RAG</span>'
                '<span class="panel-header-label" style="color:#1e3a8a;">Agente RAG con documentos reales</span>'
                '</div>'
                f'<div class="panel-header-right"><span class="panel-header-sub">Verificado + citas trazables</span>{mem_pill_html}</div>'
                '</div>'
                '<div class="panel-body" style="justify-content:center; align-items:center; color:#9ca3af; font-size:11.5px; text-align:center;">'
                'La respuesta fundamentada, verificada y con citas reales de los documentos aparecerá aquí en vivo'
                '</div></div>',
                unsafe_allow_html=True,
            )

        _render_pipeline_steps(None, memory_used)


# ==============================================================================
# TAB 2: EVALUACIÓN DEL SISTEMA
# ==============================================================================
with tab_eval:
    st.markdown("""
<div style="background:#ffffff; border:1px solid #e5e7eb; border-left:4px solid #2563eb; border-radius:12px; padding:12px 16px; margin-bottom:14px;">
  <p style="font-size:11.5px; font-weight:700; color:#111827; margin:0 0 6px 0;">Mejoras técnicas incorporadas en esta versión</p>
  <ul style="font-size:11px; color:#374151; line-height:1.65; margin:0; padding-left:18px;">
    <li><b>Búsqueda híbrida (Vector exacto + BM25 con RRF) y pre-filtrado:</b> combina similitud semántica 100% exacta (sin compresión aproximada) con coincidencia léxica BM25 para códigos, siglas y nombres propios, acotando por proyecto/región/estado (con protección <i>Interregional</i>).</li>
    <li><b>Citas oficiales con extracto literal desplegable:</b> muestra el documento oficial limpio (ej. <i>Anexo Participación Ciudadana</i>, <i>Informe Consolidado de Evaluación</i>), titular, RCA y estado, permitiendo abrir el pasaje textual citado y distinguiendo PAC, autoridad y titular.</li>
    <li><b>Retroalimentación estructurada (Global → Documental):</b> el Agente Portafolio Global evalúa estructuradamente si requiere detalle adicional y formula la consulta puntual al Agente Documental antes de sintetizar.</li>
    <li><b>Agente QA de síntesis multi-insumo:</b> en consultas compuestas (2+ ramas), audita cifras, fechas, nombres y atribuciones frente a los insumos recuperados antes de responder y limpia jerga técnica interna.</li>
    <li><b>Memoria de 5 preguntas y guardrails dinámicos:</b> utiliza el catálogo real de los 91 proyectos para filtrar consultas fuera de ámbito e intentos de manipulación.</li>
  </ul>
</div>
""", unsafe_allow_html=True)

    st.markdown('<p style="font-size:13px; font-weight:700; color:#1a1a1a; margin-bottom:2px;">🔍 Evaluación de Retrieval (Basado en Ground Truth)</p>', unsafe_allow_html=True)

    col_ret_metrics, col_ret_chart = st.columns([1, 1])
    with col_ret_metrics:
        st.markdown("""
<div class="sidebar-card">
  <p class="sidebar-label">Promedio sobre 150 preguntas de prueba (Referencia base)</p>
  <div style="display:grid; grid-template-columns:1fr 1fr 1fr; gap:8px;">
    <div style="background:#fafafa; border:0.5px solid #e8e8e8; border-radius:10px; padding:10px; text-align:center;">
      <p class="metric-value color-green">0.81</p>
      <p style="font-size:9.5px; color:#888; margin:4px 0 0 0;">MRR</p>
      <p style="font-size:8px; color:#bbb; margin:0;">Mean Reciprocal Rank</p>
      <div class="score-bar-wrap"><div class="score-bar bar-green" style="width:81%"></div></div>
    </div>
    <div style="background:#fafafa; border:0.5px solid #e8e8e8; border-radius:10px; padding:10px; text-align:center;">
      <p class="metric-value color-green">0.78</p>
      <p style="font-size:9.5px; color:#888; margin:4px 0 0 0;">nDCG</p>
      <p style="font-size:8px; color:#bbb; margin:0;">Disc. Cum. Gain</p>
      <div class="score-bar-wrap"><div class="score-bar bar-green" style="width:78%"></div></div>
    </div>
    <div style="background:#fafafa; border:0.5px solid #e8e8e8; border-radius:10px; padding:10px; text-align:center;">
      <p class="metric-value color-green">87%</p>
      <p style="font-size:9.5px; color:#888; margin:4px 0 0 0;">Cov. Keywords</p>
      <p style="font-size:8px; color:#bbb; margin:0;">Keywords en top-10</p>
      <div class="score-bar-wrap"><div class="score-bar bar-green" style="width:87%"></div></div>
    </div>
  </div>
  <div style="margin-top:10px; padding:8px 11px; background:#EAF3DE; border-radius:8px; border:0.5px solid #b3d68a;">
    <p style="font-size:10.5px; color:#27500A; line-height:1.6; margin:0;">
      <strong>Cómo funciona:</strong> Cada pregunta del test set incluye palabras clave indispensables. Evaluamos en qué posición aparece el primer fragmento relevante (MRR) y el ordenamiento semántico (nDCG).
    </p>
  </div>
</div>
""", unsafe_allow_html=True)

    with col_ret_chart:
        st.markdown("""
<div class="sidebar-card" style="height:100%;">
  <p class="sidebar-label">MRR por Categoría de Pregunta</p>
  <div style="display:flex; flex-direction:column; gap:6px;">
    <div style="display:flex; align-items:center; gap:8px;"><span style="font-size:10.5px; color:#555; width:78px; text-align:right;">direct_fact</span><div class="score-bar-wrap" style="flex:1; height:14px;"><div class="score-bar bar-green" style="width:91%;"></div></div><span style="font-size:10px; font-weight:700;">0.91</span></div>
    <div style="display:flex; align-items:center; gap:8px;"><span style="font-size:10.5px; color:#555; width:78px; text-align:right;">conditional</span><div class="score-bar-wrap" style="flex:1; height:14px;"><div class="score-bar bar-green" style="width:85%;"></div></div><span style="font-size:10px; font-weight:700;">0.85</span></div>
    <div style="display:flex; align-items:center; gap:8px;"><span style="font-size:10.5px; color:#555; width:78px; text-align:right;">temporal</span><div class="score-bar-wrap" style="flex:1; height:14px;"><div class="score-bar bar-green" style="width:85%;"></div></div><span style="font-size:10px; font-weight:700;">0.85</span></div>
    <div style="display:flex; align-items:center; gap:8px;"><span style="font-size:10.5px; color:#555; width:78px; text-align:right;">comparative</span><div class="score-bar-wrap" style="flex:1; height:14px;"><div class="score-bar bar-green" style="width:82%;"></div></div><span style="font-size:10px; font-weight:700;">0.82</span></div>
    <div style="display:flex; align-items:center; gap:8px;"><span style="font-size:10.5px; color:#27500A; width:78px; text-align:right; font-weight:600;">spanning ✅</span><div class="score-bar-wrap" style="flex:1; height:14px;"><div class="score-bar bar-green" style="width:72%;"></div></div><span style="font-size:10px; font-weight:700; color:#27500A;">0.72</span></div>
  </div>
</div>
""", unsafe_allow_html=True)

    st.markdown('<p style="font-size:13px; font-weight:700; color:#1a1a1a; margin-top:12px; margin-bottom:2px;">🧑‍⚖️ Evaluación de Respuesta — LLM as Judge (Escala 1 a 5)</p>', unsafe_allow_html=True)

    col_judge_metrics, col_judge_chart = st.columns([1, 1])
    with col_judge_metrics:
        st.markdown("""
<div class="sidebar-card">
  <p class="sidebar-label">Evaluación gpt-4o-mini estructurada (Referencia base)</p>
  <div style="display:grid; grid-template-columns:1fr 1fr 1fr; gap:8px;">
    <div style="background:#fafafa; border:0.5px solid #e8e8e8; border-radius:10px; padding:10px; text-align:center;">
      <p class="metric-value color-blue">4.3</p>
      <p style="font-size:9.5px; color:#888; margin:4px 0 0 0;">Accuracy</p>
      <p style="font-size:8px; color:#bbb; margin:0;">¿Es factualmente correcto?</p>
      <div class="score-bar-wrap"><div class="score-bar bar-blue" style="width:86%"></div></div>
    </div>
    <div style="background:#fafafa; border:0.5px solid #e8e8e8; border-radius:10px; padding:10px; text-align:center;">
      <p class="metric-value color-blue">4.0</p>
      <p style="font-size:9.5px; color:#888; margin:4px 0 0 0;">Completeness</p>
      <p style="font-size:8px; color:#bbb; margin:0;">¿Cubre todo lo relevante?</p>
      <div class="score-bar-wrap"><div class="score-bar bar-blue" style="width:80%"></div></div>
    </div>
    <div style="background:#fafafa; border:0.5px solid #e8e8e8; border-radius:10px; padding:10px; text-align:center;">
      <p class="metric-value color-blue">4.4</p>
      <p style="font-size:9.5px; color:#888; margin:4px 0 0 0;">Relevance</p>
      <p style="font-size:8px; color:#bbb; margin:0;">¿Responde lo preguntado?</p>
      <div class="score-bar-wrap"><div class="score-bar bar-blue" style="width:88%"></div></div>
    </div>
  </div>
  <div style="margin-top:10px; padding:8px 11px; background:#F3F0FA; border-radius:8px; border:0.5px solid #c8b8ef;">
    <p style="font-size:10.5px; color:#4A2D8B; line-height:1.6; margin:0;">
      <strong>Cómo funciona:</strong> Un juez LLM evalúa de 1 a 5 la respuesta generada versus una de referencia. Cualquier error factual penaliza la exactitud (Accuracy = 1).
    </p>
  </div>
</div>
""", unsafe_allow_html=True)

    with col_judge_chart:
        st.markdown("""
<div class="sidebar-card" style="height:100%;">
  <p class="sidebar-label">Accuracy por Categoría (Juez LLM)</p>
  <div style="display:flex; flex-direction:column; gap:6px;">
    <div style="display:flex; align-items:center; gap:8px;"><span style="font-size:10.5px; color:#555; width:78px; text-align:right;">direct_fact</span><div class="score-bar-wrap" style="flex:1; height:14px;"><div class="score-bar bar-blue" style="width:88%;"></div></div><span style="font-size:10px; font-weight:700;">4.4 / 5</span></div>
    <div style="display:flex; align-items:center; gap:8px;"><span style="font-size:10.5px; color:#555; width:78px; text-align:right;">conditional</span><div class="score-bar-wrap" style="flex:1; height:14px;"><div class="score-bar bar-blue" style="width:84%;"></div></div><span style="font-size:10px; font-weight:700;">4.2 / 5</span></div>
    <div style="display:flex; align-items:center; gap:8px;"><span style="font-size:10.5px; color:#555; width:78px; text-align:right;">temporal</span><div class="score-bar-wrap" style="flex:1; height:14px;"><div class="score-bar bar-blue" style="width:82%;"></div></div><span style="font-size:10px; font-weight:700;">4.1 / 5</span></div>
    <div style="display:flex; align-items:center; gap:8px;"><span style="font-size:10.5px; color:#555; width:78px; text-align:right;">comparative</span><div class="score-bar-wrap" style="flex:1; height:14px;"><div class="score-bar bar-blue" style="width:80%;"></div></div><span style="font-size:10px; font-weight:700;">4.0 / 5</span></div>
    <div style="display:flex; align-items:center; gap:8px;"><span style="font-size:10.5px; color:#4A2D8B; width:78px; text-align:right; font-weight:600;">spanning ✅</span><div class="score-bar-wrap" style="flex:1; height:14px;"><div class="score-bar bar-blue" style="width:80%;"></div></div><span style="font-size:10px; font-weight:700; color:#4A2D8B;">4.0 / 5</span></div>
  </div>
</div>
""", unsafe_allow_html=True)

    st.markdown('<p style="font-size:11px; color:#999; font-weight:600; text-transform:uppercase; letter-spacing:0.07em; margin-top:14px; margin-bottom:5px;">Preguntas evaluadas</p>', unsafe_allow_html=True)

    table_rows = ""
    for t in eval_tests:
        cat_class = f"cat-{t['cat']}"
        mrr_class = "score-hi" if t["mrr"] >= 0.8 else ("score-mid" if t["mrr"] >= 0.6 else "score-lo")
        ndcg_class = "score-hi" if t["ndcg"] >= 0.8 else ("score-mid" if t["ndcg"] >= 0.6 else "score-lo")
        acc_class = "score-hi" if t["acc"] >= 4.0 else ("score-mid" if t["acc"] >= 3.0 else "score-lo")
        com_class = "score-hi" if t["com"] >= 4.0 else ("score-mid" if t["com"] >= 3.0 else "score-lo")
        rel_class = "score-hi" if t["rel"] >= 4.0 else ("score-mid" if t["rel"] >= 3.0 else "score-lo")
        table_rows += (
            f"<tr>"
            f'<td style="font-weight:500; font-size:11px; color:#1a1a1a;">{html.escape(t["q"])}</td>'
            f'<td><span class="mockup-pill-cat {cat_class}">{html.escape(t["cat"])}</span></td>'
            f'<td style="text-align:center;"><span class="mockup-score-pill {mrr_class}">{t["mrr"]:.2f}</span></td>'
            f'<td style="text-align:center;"><span class="mockup-score-pill {ndcg_class}">{t["ndcg"]:.2f}</span></td>'
            f'<td style="text-align:center;"><span class="mockup-score-pill {acc_class}">{t["acc"]:.1f}</span></td>'
            f'<td style="text-align:center;"><span class="mockup-score-pill {com_class}">{t["com"]:.1f}</span></td>'
            f'<td style="text-align:center;"><span class="mockup-score-pill {rel_class}">{t["rel"]:.1f}</span></td>'
            f"</tr>"
        )

    st.markdown(
        '<table class="mockup-table"><thead><tr>'
        '<th>Pregunta</th><th>Categoría</th>'
        '<th style="text-align:center;">MRR</th><th style="text-align:center;">nDCG</th>'
        '<th style="text-align:center;">Accuracy</th><th style="text-align:center;">Complet.</th>'
        '<th style="text-align:center;">Relevance</th>'
        f'</tr></thead><tbody>{table_rows}</tbody></table>',
        unsafe_allow_html=True,
    )
    st.markdown("<br>", unsafe_allow_html=True)

    selected_eval_q = st.selectbox(
        label="Selecciona una pregunta de la tabla anterior para ver el reporte detallado del Juez LLM:",
        options=[t["q"] for t in eval_tests],
    )
    eval_item = next(t for t in eval_tests if t["q"] == selected_eval_q)

    col_det_ret, col_det_judge = st.columns(2)
    with col_det_ret:
        st.markdown(
            '<div class="sidebar-card"><p class="sidebar-label">Métricas de Recuperación (Retrieval)</p>'
            '<div style="display:grid; grid-template-columns:1fr 1fr 1fr; gap:6px;">'
            f'<div style="background:#fafafa; border:0.5px solid #e8e8e8; border-radius:8px; padding:8px; text-align:center;"><p class="color-green" style="font-size:18px; font-weight:700; margin:0;">{eval_item["mrr"]:.2f}</p><p style="font-size:9.5px; color:#888; margin:2px 0 0 0;">MRR</p></div>'
            f'<div style="background:#fafafa; border:0.5px solid #e8e8e8; border-radius:8px; padding:8px; text-align:center;"><p class="color-green" style="font-size:18px; font-weight:700; margin:0;">{eval_item["ndcg"]:.2f}</p><p style="font-size:9.5px; color:#888; margin:2px 0 0 0;">nDCG</p></div>'
            f'<div style="background:#fafafa; border:0.5px solid #e8e8e8; border-radius:8px; padding:8px; text-align:center;"><p class="color-green" style="font-size:18px; font-weight:700; margin:0;">{html.escape(eval_item["cov"])}</p><p style="font-size:9.5px; color:#888; margin:2px 0 0 0;">Coverage</p></div>'
            '</div></div>',
            unsafe_allow_html=True,
        )
    with col_det_judge:
        st.markdown(
            '<div class="sidebar-card"><p class="sidebar-label">Calidad de Respuesta (LLM Judge)</p>'
            '<div style="display:grid; grid-template-columns:1fr 1fr 1fr; gap:6px;">'
            f'<div style="background:#fafafa; border:0.5px solid #e8e8e8; border-radius:8px; padding:8px; text-align:center;"><p class="color-blue" style="font-size:18px; font-weight:700; margin:0;">{eval_item["acc"]:.1f}/5</p><p style="font-size:9.5px; color:#888; margin:2px 0 0 0;">Accuracy</p></div>'
            f'<div style="background:#fafafa; border:0.5px solid #e8e8e8; border-radius:8px; padding:8px; text-align:center;"><p class="color-blue" style="font-size:18px; font-weight:700; margin:0;">{eval_item["com"]:.1f}/5</p><p style="font-size:9.5px; color:#888; margin:2px 0 0 0;">Completeness</p></div>'
            f'<div style="background:#fafafa; border:0.5px solid #e8e8e8; border-radius:8px; padding:8px; text-align:center;"><p class="color-blue" style="font-size:18px; font-weight:700; margin:0;">{eval_item["rel"]:.1f}/5</p><p style="font-size:9.5px; color:#888; margin:2px 0 0 0;">Relevance</p></div>'
            '</div></div>',
            unsafe_allow_html=True,
        )

    col_text_gen, col_text_ref = st.columns(2)
    with col_text_gen:
        st.markdown(
            '<div class="compare-panel" style="margin-top:5px;">'
            '<div class="panel-header" style="background:#fafafa;"><span class="panel-header-label">Respuesta Generada (RAG)</span></div>'
            f'<div style="padding:11px 13px; font-size:11.5px; color:#333; line-height:1.6;">{html.escape(eval_item["generated"])}</div>'
            '</div>',
            unsafe_allow_html=True,
        )
    with col_text_ref:
        st.markdown(
            '<div class="compare-panel" style="margin-top:5px;">'
            '<div class="panel-header" style="background:#fafafa;"><span class="panel-header-label">Respuesta de Referencia (Ground Truth)</span></div>'
            f'<div style="padding:11px 13px; font-size:11.5px; color:#333; line-height:1.6;">{html.escape(eval_item["reference"])}</div>'
            '</div>',
            unsafe_allow_html=True,
        )

    st.markdown(
        '<div style="background:#F3F0FA; border:0.5px solid #c8b8ef; border-radius:10px; padding:11px 13px; margin-top:5px; margin-bottom:15px;">'
        '<p style="font-size:10px; font-weight:600; color:#4A2D8B; text-transform:uppercase; letter-spacing:0.06em; margin:0 0 6px 0;">🧑‍⚖️ Feedback del Juez LLM</p>'
        f'<p style="font-size:11.5px; color:#3a2a5a; line-height:1.6; margin:0;">{html.escape(eval_item["feedback"])}</p>'
        '</div>',
        unsafe_allow_html=True,
    )

# ── Sección explicativa inferior: alcance y glosario ─────────────────────────
st.markdown("""
<div class="context-guide-panel">
  <p class="context-guide-title">📚 Alcance de los Datos y Glosario Ambiental</p>
  <div class="scope-grid">
    <div class="scope-box">
      <b>📅 Cobertura temporal y portafolio</b><br>
      Portafolio curado de <b>91 megaproyectos mineros</b> (inversiones mayores a <b>USD 100 millones</b>) evaluados en Chile entre <b>1997 y enero de 2024</b>, con <b>149.341 fragmentos</b> de documentos oficiales indexados.
    </div>
    <div class="scope-box">
      <b>🧭 Límite de alcance y uso en contingencias</b><br>
      No incluye operaciones anteriores a 1997 ni fiscalizaciones posteriores a enero de 2024. Ante contingencias recientes (como Los Bronces, nov–dic 2026), permite auditar <b>alertas previas, riesgos advertidos y compromisos históricos</b> ya registrados en el expediente.
    </div>
  </div>
  <p class="glossary-label">Glosario Regulatorio Ambiental</p>
  <div class="glossary-grid">
    <div class="glossary-card">
      <p class="glossary-term">SEIA</p>
      <p class="glossary-full">Sistema de Evaluación de Impacto Ambiental</p>
      <p class="glossary-desc">Proceso oficial del Estado de Chile mediante el cual se evalúan los impactos ambientales de grandes proyectos antes de autorizar su ejecución.</p>
    </div>
    <div class="glossary-card">
      <p class="glossary-term">RCA</p>
      <p class="glossary-full">Resolución de Calificación Ambiental</p>
      <p class="glossary-desc">Permiso ambiental final (aprobatorio o de rechazo) que fija condiciones obligatorias, medidas de mitigación, monitoreos y compromisos exigibles al titular.</p>
    </div>
    <div class="glossary-card">
      <p class="glossary-term">ICE</p>
      <p class="glossary-full">Informe Consolidado de Evaluación</p>
      <p class="glossary-desc">Informe técnico final del Servicio de Evaluación Ambiental (SEA) que sintetiza las evaluaciones de los organismos públicos y sustenta la recomendación de calificación.</p>
    </div>
    <div class="glossary-card">
      <p class="glossary-term">ICSARA</p>
      <p class="glossary-full">Solicitud de Aclaraciones, Rectificaciones y/o Ampliaciones</p>
      <p class="glossary-desc">Documento donde las autoridades sectoriales (DGA, SMA, Sernageomin, Seremis, etc.) formulan observaciones técnicas y exigen correcciones al proyecto.</p>
    </div>
  </div>
</div>
""", unsafe_allow_html=True)

# ── Footer limpio de V1 ──────────────────────────────────────────────────────
st.markdown("""
<div class="app-footer">
  <span class="footer-left">Stack del Proyecto RAG</span>
  <div class="api-badges">
    <span class="api-badge"><span class="api-badge-dot" style="background:#5a9e2f"></span><b>SEA API</b>&nbsp;<span style="opacity:.55;">Datos</span></span>
    <span class="footer-sep">|</span>
    <span class="api-badge"><span class="api-badge-dot" style="background:#10a37f"></span><b>OpenAI</b>&nbsp;<span style="opacity:.55;">Embeddings</span></span>
    <span class="footer-sep">|</span>
    <span class="api-badge"><span class="api-badge-dot" style="background:#378ADD"></span><b>LanceDB</b>&nbsp;<span style="opacity:.55;">Retrieval</span></span>
    <span class="footer-sep">|</span>
    <span class="api-badge"><span class="api-badge-dot" style="background:#555"></span><b>GPT-4o mini / 4o</b>&nbsp;<span style="opacity:.55;">Generación</span></span>
    <span class="footer-sep">|</span>
    <span class="api-badge"><span class="api-badge-dot" style="background:#FF4B4B"></span><b>Streamlit</b>&nbsp;<span style="opacity:.55;">Frontend</span></span>
    <span class="footer-sep">|</span>
    <span class="api-badge"><span class="api-badge-dot" style="background:#FFD21E"></span><b>Hugging Face</b>&nbsp;<span style="opacity:.55;">Dataset</span></span>
    <span class="footer-sep">|</span>
    <span class="api-badge"><span class="api-badge-dot" style="background:#1a1a1a"></span><b>GitHub</b>&nbsp;<span style="opacity:.55;">Repositorio</span></span>
    <span class="footer-sep">|</span>
    <span class="api-badge"><span class="api-badge-dot" style="background:#FF4B4B"></span><b>Streamlit Cloud</b>&nbsp;<span style="opacity:.55;">Deploy</span></span>
  </div>
</div>
""", unsafe_allow_html=True)
