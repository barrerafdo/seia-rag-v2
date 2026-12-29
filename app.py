import html
import os
import re
import sys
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
AGENT_VERSION = "v2-rag-feedback"

st.set_page_config(
    page_title="SEIA RAG — Explorador de expedientes ambientales",
    page_icon="📄",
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

.mockup-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 1.1rem;
    width: 100%;
    background: #ffffff;
    padding: 16px 24px;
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
    padding: 10px 18px; display: flex; align-items: center; gap: 8px;
    border-bottom: 1px solid #f3f4f6;
}
.panel-badge {
    font-size: 9px; font-weight: 700; padding: 3px 8px; border-radius: 999px;
    letter-spacing: 0.05em; text-transform: uppercase;
}
.badge-norag { background: #fee2e2; color: #991b1b; }
.badge-rag   { background: #dbeafe; color: #1e40af; }
.panel-header-label { font-size: 12px; font-weight: 700; }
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
.source-cards { max-height: 185px; overflow-y: auto; padding-right: 4px; }
.source-card {
    padding: 8px 12px; border-radius: 10px; background: #f8fafc;
    border: 1px solid #e2e8f0; margin-bottom: 6px;
}
.source-doc { font-size: 11px; font-weight: 700; color: #1e3a8a; margin: 0; }
.source-meta { font-size: 9.5px; color: #475569; margin: 2px 0 0 0; }
.source-score {
    font-size: 9.5px; font-weight: 600; color: #64748b; background: #f1f5f9;
    padding: 2px 6px; border-radius: 4px; white-space: nowrap;
}

/* Diagrama de flujo conectado con retroalimentación */
.flow-panel {
    background: #ffffff; border: 1px solid #e5e7eb; border-radius: 16px;
    padding: 18px 20px; margin-top: 14px; box-shadow: 0 1px 3px 0 rgba(0,0,0,0.05);
}
.flow-label {
    font-size: 11px; font-weight: 700; color: #374151;
    letter-spacing: 0.08em; text-transform: uppercase; margin-bottom: 14px;
    display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 8px;
}
.flow-legend { font-size: 9.5px; font-weight: 500; text-transform: none; letter-spacing: 0; color: #6b7280; }
.flow-grid {
    display: flex; align-items: center; justify-content: space-between; gap: 8px; flex-wrap: wrap;
}
.flow-branch {
    display: flex; flex-direction: column; gap: 8px; flex: 1.35 1 250px; min-width: 220px;
}
.flow-arrow {
    color: #94a3b8; font-size: 15px; font-weight: 700; padding: 0 2px; flex: 0 0 auto; text-align: center;
}
.flow-arrow-active { color: #2563eb; }
.flow-node {
    border: 1px solid #e5e7eb; border-radius: 12px; padding: 10px 12px;
    background: #f9fafb; flex: 1 1 145px; min-width: 135px;
    transition: all 0.2s ease;
}
.flow-node.node-active {
    border-color: #3b82f6; background: #eff6ff;
    box-shadow: 0 4px 10px -2px rgba(37,99,235,0.12);
}
.flow-node.node-blocked {
    border-color: #f59e0b; background: #fffbeb;
    box-shadow: 0 4px 10px -2px rgba(245,158,11,0.15);
}
.flow-node.node-verified {
    border-color: #16a34a; background: #f0fdf4;
    box-shadow: 0 4px 10px -2px rgba(22,163,74,0.12);
}
.flow-node.node-corrected {
    border-color: #6366f1; background: #eef2ff;
    box-shadow: 0 4px 10px -2px rgba(99,102,241,0.14);
}
.node-top { display: flex; justify-content: space-between; align-items: center; margin-bottom: 3px; gap: 4px; }
.node-num { font-size: 9.5px; font-weight: 700; color: #9ca3af; }
.node-active .node-num { color: #2563eb; }
.node-blocked .node-num { color: #d97706; }
.node-verified .node-num { color: #15803d; }
.node-corrected .node-num { color: #4f46e5; }
.node-time { font-size: 9px; font-weight: 600; color: #64748b; background: #ffffff; border: 1px solid #e2e8f0; border-radius: 999px; padding: 1px 6px; }
.node-name { font-size: 11px; font-weight: 700; color: #111827; margin: 0 0 3px 0; }
.node-active .node-name { color: #1e40af; }
.node-blocked .node-name { color: #92400e; }
.node-verified .node-name { color: #166534; }
.node-corrected .node-name { color: #3730a3; }
.node-detail { font-size: 9.5px; color: #4b5563; line-height: 1.4; margin: 0; }
.node-chip {
    margin-top: 6px; font-size: 8.8px; background: #dbeafe; color: #1e3a8a;
    border-radius: 6px; padding: 4px 7px; line-height: 1.35; font-weight: 500;
    word-break: break-word;
}
.feedback-bridge {
    border: 1px dashed #cbd5e1; border-radius: 8px; padding: 4px 8px;
    font-size: 9px; color: #64748b; background: #f8fafc; text-align: center;
}
.feedback-bridge.fb-active {
    border-color: #d97706; color: #92400e; background: #fffbeb; font-weight: 700;
}
.loop-row {
    display: flex; align-items: center; justify-content: center; gap: 10px;
    margin-top: 10px; padding-top: 10px; border-top: 1px dashed #e5e7eb;
    font-size: 9.5px; color: #64748b; flex-wrap: wrap;
}
.loop-pill {
    padding: 3px 10px; border-radius: 999px; border: 1px solid #e2e8f0; background: #f8fafc;
}
.loop-pill.loop-on {
    border-color: #93c5fd; background: #eff6ff; color: #1e40af; font-weight: 600;
}
.loop-pill.loop-fb-on {
    border-color: #fcd34d; background: #fffbeb; color: #92400e; font-weight: 600;
}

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


# ── Helpers de renderizado del Diagrama Conectado con Retroalimentación ──────

def _render_connected_flow(last_turn: Optional[Dict[str, Any]], memory_used: int) -> None:
    """Renderiza el diagrama de flujo conectado con lazos de retroalimentación."""
    if not last_turn:
        st.markdown(
            '<div class="flow-panel">'
            '<div class="flow-label">'
            '<span>Flujo de análisis documental — arquitectura conectada con retroalimentación</span>'
            '<span class="flow-legend">Envía una consulta para ver el recorrido en vivo</span>'
            '</div>'
            '<div class="flow-grid">'
            f'<div class="flow-node"><div class="node-top"><span class="node-num">01</span></div><p class="node-name">Consulta + Memoria</p><p class="node-detail">Contextualiza seguimientos (máx. {MAX_HISTORY_TURNS} preguntas)</p></div>'
            '<div class="flow-arrow">→</div>'
            '<div class="flow-node"><div class="node-top"><span class="node-num">02</span></div><p class="node-name">Guardrails & Enrutador</p><p class="node-detail">Catálogo real de 91 proyectos + descomposición</p></div>'
            '<div class="flow-arrow">→</div>'
            '<div class="flow-branch">'
            '<div class="flow-node"><div class="node-top"><span class="node-num">03A</span></div><p class="node-name">Búsqueda en Expedientes</p><p class="node-detail">Pre-filtro por proyecto/región (k=20) + RankGPT</p></div>'
            '<div class="feedback-bridge">↩ Si el consolidado no basta, retroalimenta a Expedientes</div>'
            '<div class="flow-node"><div class="node-top"><span class="node-num">03B</span></div><p class="node-name">Reporte Consolidado</p><p class="node-detail">Visión transversal del portafolio completo</p></div>'
            '</div>'
            '<div class="flow-arrow">→</div>'
            '<div class="flow-node"><div class="node-top"><span class="node-num">04</span></div><p class="node-name">Síntesis</p><p class="node-detail">Integra hallazgos y atribuye fuente</p></div>'
            '<div class="flow-arrow">⇄</div>'
            '<div class="flow-node"><div class="node-top"><span class="node-num">05</span></div><p class="node-name">Verificador de Evidencia</p><p class="node-detail">Contrasta cifras y aplica Zero-Leak</p></div>'
            '<div class="flow-arrow">→</div>'
            '<div class="flow-node"><div class="node-top"><span class="node-num">OUT</span></div><p class="node-name">Respuesta Final</p><p class="node-detail">Con citas reales de archivo origen</p></div>'
            '</div>'
            '</div>',
            unsafe_allow_html=True,
        )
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

    # Estados CSS de cada nodo
    n1_cls = "flow-node node-active"
    n2_cls = "flow-node node-blocked" if is_blocked else "flow-node node-active"
    n3a_cls = "flow-node node-active" if exp_steps else "flow-node"
    n3b_cls = "flow-node node-active" if glb_steps else "flow-node"
    fb_cls = "feedback-bridge fb-active" if fb_steps else "feedback-bridge"
    n4_cls = "flow-node" if is_blocked else "flow-node node-active"
    if is_blocked or not ver_step:
        n5_cls = "flow-node"
        n5_detail = "Omitido por bloqueo preventivo" if is_blocked else "Sin auditoría"
        n5_time = ""
    else:
        audit_status = str(ver_step.get("audit_status") or "verificado")
        n5_cls = "flow-node node-corrected" if audit_status == "corregido" else "flow-node node-verified"
        prefix = "Corregido" if audit_status == "corregido" else "Verificado"
        n5_detail = f"{prefix}: {html.escape(str(ver_step.get('answer') or ''))}"
        n5_time = f'<span class="node-time">{float(ver_step.get("time_seconds", 0.0)):.2f}s</span>'
    nout_cls = "flow-node node-blocked" if is_blocked else "flow-node node-verified"

    n1_chip = (
        f'<div class="node-chip">Reescrita: {html.escape(rewritten[:95])}</div>'
        if was_rewritten
        else ""
    )
    if is_blocked:
        reason = html.escape(str(last_turn.get("block_reason") or "fuera_de_tema"))
        n2_detail = f"Bloqueado ({reason}) antes de consultar expedientes"
        n2_time = (
            f'<span class="node-time">{float(guard_step.get("time_seconds", 0.0)):.2f}s</span>'
            if guard_step
            else ""
        )
    else:
        n2_detail = f"Dominio válido · {len(exp_steps) + len(glb_steps)} sub-consulta(s)"
        n2_time = ""

    if exp_steps:
        exp_time = sum(float(s.get("time_seconds", 0.0)) for s in exp_steps)
        n3a_time = f'<span class="node-time">{exp_time:.2f}s</span>'
        filters = [str(s.get("filter_used")) for s in exp_steps if s.get("filter_used")]
        n_sources = sum(len(s.get("sources") or []) for s in exp_steps)
        n3a_detail = f"{len(exp_steps)} búsqueda(s) (k=20 + RankGPT) · {n_sources} fuente(s)"
        n3a_chip = (
            f'<div class="node-chip">Filtro: {html.escape(filters[0][:90])}</div>'
            if filters
            else ""
        )
    else:
        n3a_time = ""
        n3a_detail = "No requerida en este turno"
        n3a_chip = ""

    if glb_steps:
        glb_time = sum(float(s.get("time_seconds", 0.0)) for s in glb_steps)
        n3b_time = f'<span class="node-time">{glb_time:.2f}s</span>'
        n3b_detail = f"{len(glb_steps)} lectura(s) del portafolio consolidado"
    else:
        n3b_time = ""
        n3b_detail = "No requerida en este turno"

    fb_label = (
        f"↩ Retroalimentación activada: {len(fb_steps)} consulta(s) complementada(s) en Expedientes"
        if fb_steps
        else "↩ Si el consolidado no basta, retroalimenta a Expedientes"
    )
    n4_detail = (
        "No ejecutada por bloqueo"
        if is_blocked
        else (
            f"Integró {len(exp_steps) + len(glb_steps)} fuente(s) de evidencia"
            if (len(exp_steps) + len(glb_steps)) > 1
            else "Consolidación directa con atribución de origen"
        )
    )
    nout_detail = (
        "Aviso de ámbito/seguridad (no consume memoria)"
        if is_blocked
        else f"Entregada con {len(last_turn.get('sources') or [])} cita(s) trazable(s)"
    )

    arr_main = "flow-arrow" if is_blocked else "flow-arrow flow-arrow-active"
    loop_fb_cls = "loop-pill loop-fb-on" if fb_steps else "loop-pill"
    loop_ver_cls = "loop-pill loop-on" if (not is_blocked and ver_step) else "loop-pill"
    loop_mem_cls = "loop-pill loop-on" if was_rewritten else "loop-pill"

    st.markdown(
        '<div class="flow-panel">'
        '<div class="flow-label">'
        '<span>Flujo de análisis documental — recorrido del último turno</span>'
        '<span class="flow-legend">Las líneas resaltadas indican rutas y retroalimentaciones activas</span>'
        '</div>'
        '<div class="flow-grid">'
        f'<div class="{n1_cls}"><div class="node-top"><span class="node-num">01</span></div><p class="node-name">Consulta + Memoria</p><p class="node-detail">Memoria activa ({memory_used}/{MAX_HISTORY_TURNS} preguntas)</p>{n1_chip}</div>'
        f'<div class="{arr_main}">→</div>'
        f'<div class="{n2_cls}"><div class="node-top"><span class="node-num">02</span>{n2_time}</div><p class="node-name">Guardrails & Enrutador</p><p class="node-detail">{n2_detail}</p></div>'
        f'<div class="{arr_main}">→</div>'
        '<div class="flow-branch">'
        f'<div class="{n3a_cls}"><div class="node-top"><span class="node-num">03A</span>{n3a_time}</div><p class="node-name">Búsqueda en Expedientes</p><p class="node-detail">{n3a_detail}</p>{n3a_chip}</div>'
        f'<div class="{fb_cls}">{fb_label}</div>'
        f'<div class="{n3b_cls}"><div class="node-top"><span class="node-num">03B</span>{n3b_time}</div><p class="node-name">Reporte Consolidado</p><p class="node-detail">{n3b_detail}</p></div>'
        '</div>'
        f'<div class="{arr_main}">→</div>'
        f'<div class="{n4_cls}"><div class="node-top"><span class="node-num">04</span></div><p class="node-name">Síntesis</p><p class="node-detail">{n4_detail}</p></div>'
        f'<div class="{arr_main}">⇄</div>'
        f'<div class="{n5_cls}"><div class="node-top"><span class="node-num">05</span>{n5_time}</div><p class="node-name">Verificador de Evidencia</p><p class="node-detail">{n5_detail}</p></div>'
        f'<div class="{arr_main}">→</div>'
        f'<div class="{nout_cls}"><div class="node-top"><span class="node-num">OUT</span></div><p class="node-name">Respuesta Final</p><p class="node-detail">{nout_detail}</p></div>'
        '</div>'
        '<div class="loop-row">'
        f'<span class="{loop_mem_cls}">↩ Memoria → Reescritura contextual</span>'
        f'<span class="{loop_fb_cls}">↩ Reporte Consolidado → Expedientes</span>'
        f'<span class="{loop_ver_cls}">⇄ Síntesis ↔ Verificador de Evidencia</span>'
        '</div>'
        '</div>',
        unsafe_allow_html=True,
    )


# ── Header y Descripción de Valor (estilo V1) ────────────────────────────────

st.markdown("""
<div class="mockup-header">
  <div>
    <p class="mockup-title">SEIA RAG — Explorador de expedientes ambientales</p>
    <p class="mockup-sub">Búsqueda semántica sobre RCAs, ICEs e ICSARAs del Sistema de Evaluación de Impacto Ambiental de Chile</p>
  </div>
  <div style="display:flex; flex-direction:column; align-items:flex-end; gap:5px; flex-shrink:0;">
    <span class="mockup-badge">Portafolio · Fernando Barrera G.</span>
    <span style="font-size:10px; color:#6b7280;">Data Scientist &nbsp;·&nbsp; LLM Engineer &nbsp;·&nbsp; RAG Specialist</span>
    <a href="mailto:barrera.fdo@outlook.com" style="font-size:10px; color:#2563eb; text-decoration:none;">barrera.fdo@outlook.com</a>
  </div>
</div>
""", unsafe_allow_html=True)

st.markdown("""
<div style="background:#ffffff; border:1px solid #e5e7eb; border-left:4px solid #2563eb; border-radius:12px; padding:14px 18px; margin-bottom:14px; box-shadow:0 1px 3px rgba(0,0,0,0.04);">
  <p style="font-size:12px; font-weight:700; color:#111827; margin:0 0 6px 0;">¿Qué problema resuelve este sistema?</p>
  <p style="font-size:11.5px; color:#374151; line-height:1.7; margin:0 0 10px 0;">
    El <b>SEIA</b> genera miles de documentos técnicos altamente complejos que son <strong>difíciles de auditar y analizar</strong> sin herramientas especializadas.
    Este sistema combina búsqueda documental pre-filtrada sobre <strong>91 megaproyectos mineros</strong> (149.341 fragmentos), lectura del Reporte Consolidado,
    <strong>retroalimentación automática</strong> cuando falta detalle y <strong>verificación contra evidencia</strong>, respondiendo en lenguaje natural con fuentes reales citadas.
  </p>
  <div style="background:#f8fafc; border-radius:8px; padding:8px 12px; border:0.5px solid #e2e8f0; display:grid; grid-template-columns:repeat(auto-fit, minmax(200px, 1fr)); gap:8px; margin-bottom:10px;">
    <div style="font-size:10px; color:#475569;"><b style="color:#1e3a8a;">SEIA:</b> Sistema de Evaluación de Impacto Ambiental (regulador chileno).</div>
    <div style="font-size:10px; color:#475569;"><b style="color:#1e3a8a;">RCA:</b> Resolución de Calificación Ambiental (permiso ambiental final).</div>
    <div style="font-size:10px; color:#475569;"><b style="color:#1e3a8a;">ICE:</b> Informe Consolidado de Evaluación (estudio técnico de evaluación).</div>
    <div style="font-size:10px; color:#475569;"><b style="color:#1e3a8a;">ICSARA:</b> Solicitud de Aclaraciones y Rectificaciones (observaciones de autoridades).</div>
  </div>
  <p style="font-size:10.5px; color:#4b5563; line-height:1.5; margin:0; padding-top:6px; border-top:1px dashed #e5e7eb;">
    📅 <b>Alcance de los Datos:</b> Portafolio curado de <b>91 megaproyectos mineros</b> (inversiones &gt; $100M USD) evaluados entre <b>1997</b> y <b>enero de 2024</b>. No incluye operaciones históricas pre-1997 ni fiscalizaciones posteriores a esa fecha.
  </p>
</div>
""", unsafe_allow_html=True)

with st.expander("🗄️ Ver esquema de metadatos indexados en la base de expedientes"):
    st.markdown("""
<div style="font-size: 11.5px; color: #374151; line-height: 1.6;">
  Cada fragmento está enriquecido con metadatos estructurados para pre-filtrar con precisión y asegurar trazabilidad:
  <ul style="margin-top: 6px; padding-left: 20px; margin-bottom: 8px;">
    <li>📌 <b>proyecto:</b> Nombre oficial del megaproyecto minero.</li>
    <li>🏢 <b>empresa:</b> Titular o compañía minera responsable de la faena.</li>
    <li>📍 <b>region:</b> Región geográfica donde se localiza el proyecto (o <i>Interregional</i>).</li>
    <li>⚖️ <b>estado:</b> Estado de la Calificación Ambiental en el SEIA (Aprobado, Rechazado).</li>
    <li>📝 <b>numero_rca / fecha_rca:</b> Identificador y fecha de emisión de la RCA.</li>
    <li>📂 <b>archivo_origen / chunk_index:</b> Nombre real del documento original e índice del fragmento.</li>
  </ul>
  <span style="color: #2563eb; font-weight: 600;">💡 ¿Cómo se usan?</span> Permiten acotar la búsqueda al expediente exacto, distinguir observaciones ciudadanas (PAC) de oficios de la autoridad y construir las tarjetas de <b>Fuentes de Documentos Clave</b>.
</div>
""", unsafe_allow_html=True)


# ── Pestañas ─────────────────────────────────────────────────────────────────

tab_demo, tab_eval = st.tabs(["Demo", "Evaluación"])

# ==============================================================================
# TAB 1: DEMO (SOLO preguntas en vivo + SIN RAG vs CON RAG + Flujo conectado)
# ==============================================================================
with tab_demo:
    default_q = personas[0]["preguntas"][0]["q"]
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []
    if "last_dropdown_q" not in st.session_state:
        st.session_state.last_dropdown_q = default_q
    if "query_input" not in st.session_state:
        st.session_state.query_input = default_q
    if st.session_state.pop("clear_query_input", False):
        st.session_state.query_input = ""

    # 1. Selector de preguntas por perfil (sin respuestas estáticas)
    st.markdown('<p style="font-size: 11px; color: #6b7280; font-weight: 700; text-transform: uppercase; letter-spacing: 0.08em; margin-bottom: 2px;">1. Preguntas de Ejemplo por Perfil (Ejecución en Vivo)</p>', unsafe_allow_html=True)
    st.markdown('<p style="font-size: 10px; color: #9ca3af; margin-top: 0; margin-bottom: 8px;">Selecciona una pregunta para contrastar en tiempo real el modelo base (SIN RAG) frente a la búsqueda sobre expedientes reales (CON RAG):</p>', unsafe_allow_html=True)

    dropdown_options: List[tuple] = []
    default_index = 0
    for p in personas:
        for q_item in p["preguntas"]:
            label = f"{p['emoji']} [{p['nombre']}] — {q_item['q']}"
            dropdown_options.append((label, q_item["q"]))
            if q_item["q"] == st.session_state.last_dropdown_q:
                default_index = len(dropdown_options) - 1

    selected_label = st.selectbox(
        label="Preguntas de ejemplo:",
        options=[opt[0] for opt in dropdown_options],
        index=default_index,
        label_visibility="collapsed",
    )
    selected_q = next(opt[1] for opt in dropdown_options if opt[0] == selected_label)
    if selected_q != st.session_state.last_dropdown_q:
        st.session_state.last_dropdown_q = selected_q
        st.session_state.query_input = selected_q
        st.rerun()

    # Nota sobria de alcance si la consulta seleccionada refiere a Los Bronces (sin spoilers)
    if "los bronces" in (st.session_state.query_input or "").lower():
        st.caption(
            "📌 Nota de alcance: frente a la contingencia de Los Bronces (nov–dic 2026), los documentos indexados corresponden al expediente histórico del SEIA hasta enero de 2024 (RCA N° 1036, 1.489 fragmentos) para auditar alertas previas."
        )

    # 2. Barra visual de memoria (5 preguntas) + Guardrails
    valid_turns_count = sum(1 for t in st.session_state.chat_history if not t.get("blocked"))
    memory_used = min(valid_turns_count, MAX_HISTORY_TURNS)
    remaining_questions = max(MAX_HISTORY_TURNS - valid_turns_count, 0)
    memory_exhausted = remaining_questions == 0

    if memory_exhausted:
        banner_bg, banner_border, title_color, text_color, bar_fill = "#FEF2F2", "#FCA5A5", "#991B1B", "#7F1D1D", "#EF4444"
        status_icon = "🔒"
        status_title = f"Memoria agotada ({memory_used}/{MAX_HISTORY_TURNS} preguntas) · 🛡️ Guardrails SEIA"
        status_desc = "Alcanzaste el límite de <strong>5 preguntas con memoria</strong>. Haz clic en <strong>«Nueva conversación»</strong> para reiniciar el contador."
    elif remaining_questions == 1:
        banner_bg, banner_border, title_color, text_color, bar_fill = "#FFFBEB", "#FCD34D", "#92400E", "#78350F", "#F59E0B"
        status_icon = "⚠️"
        status_title = f"Última pregunta disponible ({memory_used}/{MAX_HISTORY_TURNS} usadas · queda 1) · 🛡️ Guardrails SEIA"
        status_desc = "Te queda <strong>1 pregunta</strong> con memoria antes de reiniciar. Las consultas bloqueadas por guardrails no consumen memoria."
    else:
        banner_bg, banner_border, title_color, text_color, bar_fill = "#EFF6FF", "#93C5FD", "#1E3A8A", "#1E40AF", "#2563EB"
        status_icon = "🧠"
        status_title = f"Memoria del chat: {memory_used}/{MAX_HISTORY_TURNS} preguntas usadas · Te quedan {remaining_questions} · 🛡️ Guardrails SEIA"
        status_desc = "Puedes escribir preguntas libres o de seguimiento (ej. <em>«¿y en qué región está?»</em>). Los <strong>guardrails</strong> filtran temas ajenos al portafolio minero / SEIA."

    segments_html = "".join(
        f'<div style="flex:1; height:6px; border-radius:999px; background:{bar_fill if i < memory_used else "#E2E8F0"};"></div>'
        for i in range(MAX_HISTORY_TURNS)
    )
    st.markdown(
        f'<div style="background:{banner_bg}; border:0.5px solid {banner_border}; border-radius:10px; padding:10px 14px; margin:10px 0;">'
        '<div style="display:flex; align-items:flex-start; gap:8px;">'
        f'<span style="font-size:14px; flex-shrink:0;">{status_icon}</span>'
        '<div style="flex:1;">'
        '<div style="display:flex; justify-content:space-between; align-items:center; gap:8px; flex-wrap:wrap; margin-bottom:4px;">'
        f'<p style="font-size:10.5px; color:{title_color}; font-weight:700; margin:0;">{status_title}</p>'
        f'<span style="font-size:10px; font-weight:700; color:{title_color}; background:#ffffff; border:1px solid {banner_border}; padding:1px 8px; border-radius:999px;">{remaining_questions}/{MAX_HISTORY_TURNS} disponibles</span>'
        '</div>'
        f'<div style="display:flex; gap:5px; margin:5px 0 6px 0;">{segments_html}</div>'
        f'<p style="font-size:10px; color:{text_color}; margin:0; line-height:1.5;">{status_desc}</p>'
        '</div></div></div>',
        unsafe_allow_html=True,
    )

    st.markdown('<p style="font-size: 11px; color: #6b7280; font-weight: 700; text-transform: uppercase; letter-spacing: 0.08em; margin-top: 8px; margin-bottom: 4px;">2. Ejecutar Consulta</p>', unsafe_allow_html=True)

    col_note, col_reset = st.columns([4, 1])
    with col_note:
        st.markdown("<p style='font-size:12.5px; color:#334155; margin:4px 0 0 0;'>💡 Puedes probar <b>cualquier pregunta sobre los expedientes ambientales</b> y continuar la conversación sobre el mismo proyecto.</p>", unsafe_allow_html=True)
    with col_reset:
        reset_label = "🔄 Nueva conversación" if memory_exhausted else "🗑️ Limpiar chat"
        if st.button(reset_label, use_container_width=True, disabled=len(st.session_state.chat_history) == 0):
            st.session_state.chat_history = []
            st.session_state.clear_query_input = True
            st.rerun()

    with st.form("query_form", clear_on_submit=False):
        user_query = st.text_input(
            label="Escribe tu pregunta sobre el SEIA:",
            key="query_input",
            placeholder=(
                f"Memoria agotada ({MAX_HISTORY_TURNS}/{MAX_HISTORY_TURNS}). Haz clic en «Nueva conversación»..."
                if memory_exhausted
                else f"Escribe tu pregunta ({remaining_questions} de {MAX_HISTORY_TURNS} disponibles en memoria)..."
            ),
            disabled=memory_exhausted,
            label_visibility="collapsed",
        )
        submit_label = (
            f"Memoria agotada ({MAX_HISTORY_TURNS}/{MAX_HISTORY_TURNS}) — Inicia una nueva conversación"
            if memory_exhausted
            else f"Consultar y Comparar Resultados ({memory_used}/{MAX_HISTORY_TURNS} usadas)"
        )
        submit_clicked = st.form_submit_button(submit_label, use_container_width=True, disabled=memory_exhausted)

    if submit_clicked and not memory_exhausted and user_query.strip():
        clean_query = user_query.strip()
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

        # 1. Ejecutar Guardrails + Memoria + Recuperación + Retroalimentación + Verificación
        with st.spinner("Consultando expedientes, contrastando evidencia y redactando respuesta..."):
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

        # 2. Llamar al modelo base SIN RAG solo si pasó los guardrails
        if blocked:
            norag_answer = (
                "🛡️ Consulta bloqueada por Guardrails de dominio SEIA. "
                "No se envió al modelo base para mantener el chat enfocado en expedientes mineros y evaluación ambiental de Chile."
            )
            norag_flag = "Guardrail activado: consulta fuera de ámbito o intento de manipulación."
        else:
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
        st.session_state.clear_query_input = True
        st.rerun()

    # ── Renderizado de paneles comparativos SIN RAG vs CON RAG ──
    if st.session_state.chat_history:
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
                    cards.append(
                        '<div class="source-card">'
                        '<div style="display:flex; justify-content:space-between; align-items:center; gap:8px;">'
                        '<div style="display:flex; align-items:center; gap:7px; min-width:0;">'
                        '<span style="font-size:13px; flex-shrink:0;">📄</span>'
                        '<div style="min-width:0;">'
                        f'<p class="source-doc">{html.escape(str(s.get("doc", "Expediente")))}</p>'
                        f'<p class="source-meta">{html.escape(str(s.get("seccion", "")))} · {html.escape(str(s.get("proyecto", "")))}</p>'
                        '</div></div>'
                        f'<span class="source-score">sim {html.escape(str(s.get("score", "")))}</span>'
                        '</div></div>'
                    )
                sources_html = (
                    '<div class="sources-section">'
                    f'<p class="sources-label">Fuentes de Documentos Clave ({len(cards)})</p>'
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
                '<div class="panel-header" style="background:#fff9f9;">'
                '<span class="panel-badge badge-norag">SIN RAG</span>'
                '<span class="panel-header-label" style="color:#8B1A1A;">Modelo sin acceso a expedientes</span>'
                '</div>'
                f'<div class="panel-body">{norag_turns_html}</div>'
                '</div>',
                unsafe_allow_html=True,
            )

        with col_rag:
            st.markdown(
                '<div class="compare-panel">'
                '<div class="panel-header" style="background:#F4F9FF;">'
                '<span class="panel-badge badge-rag">CON RAG</span>'
                '<span class="panel-header-label" style="color:#0C447C;">Respuesta verificada con fuentes reales</span>'
                '</div>'
                f'<div class="panel-body">{rag_turns_html}</div>'
                '</div>',
                unsafe_allow_html=True,
            )

        _render_connected_flow(st.session_state.chat_history[-1], memory_used)
    else:
        col_norag, col_rag = st.columns(2)
        with col_norag:
            st.markdown(
                '<div class="compare-panel">'
                '<div class="panel-header" style="background:#fff9f9;">'
                '<span class="panel-badge badge-norag">SIN RAG</span>'
                '<span class="panel-header-label" style="color:#8B1A1A;">Modelo sin acceso a expedientes</span>'
                '</div>'
                '<div class="panel-body" style="justify-content:center; align-items:center; color:#9ca3af; font-size:11.5px; text-align:center;">'
                'Selecciona una pregunta de ejemplo (ej. Contingencia Los Bronces) o escribe una consulta y presiona "Consultar y Comparar Resultados"'
                '</div></div>',
                unsafe_allow_html=True,
            )
        with col_rag:
            st.markdown(
                '<div class="compare-panel">'
                '<div class="panel-header" style="background:#F4F9FF;">'
                '<span class="panel-badge badge-rag">CON RAG</span>'
                '<span class="panel-header-label" style="color:#0C447C;">Respuesta verificada con fuentes reales</span>'
                '</div>'
                '<div class="panel-body" style="justify-content:center; align-items:center; color:#9ca3af; font-size:11.5px; text-align:center;">'
                'La respuesta fundamentada, verificada y con citas reales de los expedientes aparecerá aquí en vivo'
                '</div></div>',
                unsafe_allow_html=True,
            )

        _render_connected_flow(None, memory_used)


# ==============================================================================
# TAB 2: EVALUACIÓN DEL SISTEMA
# ==============================================================================
with tab_eval:
    st.markdown("""
<div style="background:#ffffff; border:1px solid #e5e7eb; border-left:4px solid #2563eb; border-radius:12px; padding:12px 16px; margin-bottom:14px;">
  <p style="font-size:11.5px; font-weight:700; color:#111827; margin:0 0 6px 0;">Mejoras técnicas incorporadas en esta versión</p>
  <ul style="font-size:11px; color:#374151; line-height:1.65; margin:0; padding-left:18px;">
    <li><b>Pre-filtrado por metadatos en expedientes:</b> acota la búsqueda al proyecto/región/estado exacto (con protección para proyectos <i>Interregional</i> como Los Bronces Integrado) y fallback automático si hay menos de 3 resultados.</li>
    <li><b>Citas con documento real y atribución de origen:</b> muestra el archivo fuente exacto (ej. <i>Anexo Participación Ciudadana</i>, <i>Resolución Aplicación Medida Provisional</i>) distinguiendo observaciones ciudadanas (PAC), autoridad y titular.</li>
    <li><b>Retroalimentación automática:</b> si el Reporte Consolidado no contiene detalle suficiente, se consulta complementariamente los expedientes antes de sintetizar.</li>
    <li><b>Verificación contra evidencia (Zero-Leak):</b> audita cifras, fechas, nombres y atribuciones antes de responder y elimina jerga técnica interna.</li>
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
