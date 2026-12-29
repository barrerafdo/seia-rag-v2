# SEIA RAG — Explorador de Expedientes Ambientales (V2)

Aplicación de búsqueda semántica y análisis documental sobre **91 megaproyectos mineros** (149.341 fragmentos de RCAs, ICEs, ICSARAs y Anexos PAC) del **Sistema de Evaluación de Impacto Ambiental (SEIA)** de Chile, evaluados entre 1997 y enero de 2024.

---

## Arquitectura V2 (Flujo conectado con retroalimentación)

```text
Consulta + Memoria (5 preguntas)
   │
   ▼
Guardrails dinámicos (catálogo real de 91 proyectos en LanceDB) & Enrutador
   ├──► Búsqueda en Expedientes (pre-filtro .where() + k=20 + RankGPT + citas reales)
   └──► Reporte Consolidado del Portafolio
             │
             └──(si falta detalle suficiente)──↩ Retroalimentación automática a Expedientes
   │
   ▼
Síntesis ⇄ Verificador de Evidencia (audita cifras, fechas, atribuciones y Zero-Leak)
   │
   ▼
Respuesta Final con Fuentes de Documentos Clave
```

### Mejoras clave respecto a V1
- **Fuente única de verdad documental:** sin capas BI paralelas que puedan contradecir el expediente real ante vacíos u outliers.
- **Pre-filtrado por metadatos en LanceDB:** protege proyectos `Interregional` (como *Los Bronces Integrado*) evitando combinar filtros incompatibles de región cuando ya hay coincidencia exacta de proyecto, con fallback automático sin filtro si hay menos de 3 resultados.
- **Citas con documento real:** cada tarjeta muestra el `archivo_origen` exacto y distingue observaciones ciudadanas (PAC), autoridad (SEA/SMA/DGA/CONAMA) y titular.
- **Retroalimentación automática:** si el Reporte Consolidado carece de detalle suficiente, se consulta complementariamente los expedientes antes de sintetizar.
- **Verificador contra evidencia:** audita cifras, fechas, nombres de proyectos y elimina jerga interna antes de mostrar la respuesta.
- **Memoria de 5 preguntas y guardrails dinámicos:** lee el catálogo real de 91 proyectos directo desde LanceDB y bloquea consultas fuera de ámbito o *prompt injection* sin consumir memoria ni llamar al modelo base.
- **Comparativa en vivo `SIN RAG` vs `CON RAG`:** solo preguntas por perfil (incluyendo **Contingencia Los Bronces**), sin respuestas estáticas precargadas.

---

## Estructura del Proyecto

```text
seia_rag_v2/
├── app.py                              # Frontend Streamlit (estética V1 + diagrama conectado)
├── core/
│   ├── db_manager.py                   # Descarga segura de LanceDB en disco de app (fuera de /tmp)
│   └── rag_agent_v2.py                 # Motor RAG con memoria, guardrails, retroalimentación y verificador
├── data/
│   ├── Documento_Dorado_SEIA.md        # Reporte Consolidado del Portafolio
│   └── lancedb_data/                   # Base vectorial LanceDB (descargada desde HF en cloud)
├── scripts/
│   └── optimize_lancedb.py             # Compactación, limpieza de versiones viejas e índice IVF_PQ
├── tests/
│   ├── test_v2_suite.py                # Suite unitaria e integración (catálogo, guardrails, memoria, filtro)
│   └── test_los_bronces_contingencia.py# Pruebas en vivo de los casos de contingencia Los Bronces
├── Dockerfile
└── requirements.txt
```

---

## Ejecución local

```bash
pip install -r requirements.txt
# Configurar OPENAI_API_KEY en .env
streamlit run app.py
```

## Pruebas

```bash
python tests/test_v2_suite.py
python tests/test_los_bronces_contingencia.py
```

## Optimización opcional de LanceDB

```bash
python scripts/optimize_lancedb.py --dry-run --db-dir data/lancedb_data
python scripts/optimize_lancedb.py --apply --db-dir data/lancedb_data
```

---

**Autor:** Fernando Barrera G. · Data Scientist · LLM Engineer · RAG Specialist · [barrera.fdo@outlook.com](mailto:barrera.fdo@outlook.com)
