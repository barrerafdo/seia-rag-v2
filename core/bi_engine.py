import json
import unicodedata
from pathlib import Path
from typing import Any, Dict, List, Optional

import lancedb
import pandas as pd

DEFAULT_DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DEFAULT_JSON_PATH = DEFAULT_DATA_DIR / "business_intelligence_global.json"
DEFAULT_DB_DIR = DEFAULT_DATA_DIR / "lancedb_data"
TABLE_NAME = "seia_chunks"


def _strip_accents(text: str) -> str:
    """Normaliza texto removiendo tildes/diacríticos y pasando a minúsculas."""
    normalized = unicodedata.normalize("NFKD", str(text))
    return "".join(ch for ch in normalized if not unicodedata.combining(ch)).lower().strip()


def _clean_str(val: Any, default: Optional[str] = None) -> Optional[str]:
    """Convierte valores nulos o 'null' en default."""
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return default
    s = str(val).strip()
    if not s or s.lower() in {"null", "none", "nan", "n/a"}:
        return default
    return s


def _normalize_tipo_proyecto(val: Any) -> str:
    """Estandariza variantes de tipo_proyecto."""
    s = _clean_str(val)
    if not s:
        return "No especificado"
    norm = _strip_accents(s)
    if "modific" in norm:
        return "Modificación"
    if "nuevo" in norm:
        return "Nuevo"
    if "continuidad" in norm:
        return "Continuidad Operacional"
    if "ampliacion" in norm:
        return "Ampliación"
    return s


def _normalize_estado(val: Any) -> str:
    """Estandariza variantes de estado_aprobacion."""
    s = _clean_str(val)
    if not s:
        return "No especificado"
    norm = _strip_accents(s)
    if "aprobad" in norm:
        return "Aprobado"
    if "rechaz" in norm:
        return "Rechazado"
    if "desist" in norm:
        return "Desistido"
    return s


def _normalize_bool(val: Any) -> Optional[bool]:
    """Normaliza valores booleanos opcionales."""
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return None
    if isinstance(val, bool):
        return val
    s = str(val).strip().lower()
    if s in {"true", "si", "sí", "1", "yes"}:
        return True
    if s in {"false", "no", "0"}:
        return False
    return None


def _safe_float(val: Any, decimals: int = 2) -> Optional[float]:
    """Convierte a float redondeado o None si es NaN."""
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return None
    try:
        f = float(val)
        if pd.isna(f):
            return None
        return round(f, decimals)
    except (TypeError, ValueError):
        return None


def _records_to_markdown(records: List[Dict[str, Any]], columns: List[str], headers: Optional[List[str]] = None) -> str:
    """Genera una tabla Markdown limpia a partir de una lista de diccionarios."""
    if not records:
        return "_Sin registros coincidentes._"
    hdrs = headers or columns
    lines = [
        "| " + " | ".join(hdrs) + " |",
        "| " + " | ".join(["---"] * len(hdrs)) + " |",
    ]
    for rec in records:
        row_cells = []
        for col in columns:
            val = rec.get(col)
            if val is None:
                cell = "—"
            elif isinstance(val, float):
                cell = f"{val:,.2f}"
            elif isinstance(val, list):
                cell = ", ".join(str(x) for x in val[:4]) + ("..." if len(val) > 4 else "")
            elif isinstance(val, bool):
                cell = "Sí" if val else "No"
            else:
                cell = str(val).replace("|", "/")
            row_cells.append(cell)
        lines.append("| " + " | ".join(row_cells) + " |")
    return "\n".join(lines)


class BIEngine:
    """
    Motor determinístico de Business Intelligence sobre el portafolio SEIA (91 proyectos).
    Todos los conteos, sumas, promedios, rankings y comparaciones se calculan en Pandas
    sin intervención matemática de LLMs.
    """

    def __init__(self, json_path: Optional[Path] = None, db_dir: Optional[Path] = None):
        self.json_path = Path(json_path) if json_path else DEFAULT_JSON_PATH
        self.db_dir = Path(db_dir) if db_dir else DEFAULT_DB_DIR

        if not self.json_path.exists():
            raise FileNotFoundError(f"No se encontró el JSON de BI en '{self.json_path}'.")

        with open(self.json_path, "r", encoding="utf-8") as f:
            raw_data = json.load(f)

        self._region_map: Dict[str, str] = self._load_region_map_from_lancedb()
        self.df = self._build_dataframe(raw_data)

    def _load_region_map_from_lancedb(self) -> Dict[str, str]:
        """Extrae pares únicos (proyecto, region) desde LanceDB de forma segura y cacheada en memoria."""
        if not self.db_dir.exists():
            return {}
        try:
            db = lancedb.connect(str(self.db_dir))
            tbl = db.open_table(TABLE_NAME)
            meta_df = (
                tbl.to_arrow()
                .select(["proyecto", "region"])
                .to_pandas()
                .drop_duplicates(subset=["proyecto"])
            )
            region_map: Dict[str, str] = {}
            for _, row in meta_df.iterrows():
                proj = _clean_str(row.get("proyecto"))
                reg = _clean_str(row.get("region"))
                if proj and reg:
                    region_map[proj] = reg
            return region_map
        except Exception:
            return {}

    def _build_dataframe(self, raw_data: List[Dict[str, Any]]) -> pd.DataFrame:
        """Construye y normaliza el DataFrame del portafolio."""
        df = pd.DataFrame(raw_data).copy()

        df["proyecto"] = df["proyecto"].apply(lambda x: _clean_str(x, "Sin nombre"))
        df["titular_empresa"] = df["titular_empresa"].apply(lambda x: _clean_str(x, "No especificado"))
        df["tipo_proyecto"] = df["tipo_proyecto"].apply(_normalize_tipo_proyecto)
        df["estado_aprobacion"] = df["estado_aprobacion"].apply(_normalize_estado)
        df["requiere_consulta_indigena"] = df["requiere_consulta_indigena"].apply(_normalize_bool)

        for num_col in ["inversion_mm_usd", "vida_util_anos", "tasa_procesamiento_tpd"]:
            df[num_col] = pd.to_numeric(df[num_col], errors="coerce")

        for list_col in [
            "minerales_principales",
            "comunas_afectadas",
            "obras_principales",
            "focos_ambientales_criticos",
        ]:
            df[list_col] = df[list_col].apply(lambda x: x if isinstance(x, list) else [])

        if "region" not in df.columns:
            df["region"] = None
        df["region"] = df.apply(
            lambda r: _clean_str(r.get("region"))
            or self._region_map.get(r["proyecto"], "No especificada"),
            axis=1,
        )
        return df

    def get_project_names(self) -> List[str]:
        """Retorna la lista ordenada de nombres de proyectos únicos."""
        return sorted(self.df["proyecto"].dropna().unique().tolist())

    def get_company_names(self) -> List[str]:
        """Retorna la lista ordenada de titulares/empresas únicos (excluyendo 'No especificado')."""
        companies = [
            c for c in self.df["titular_empresa"].dropna().unique().tolist()
            if c != "No especificado"
        ]
        return sorted(companies)

    def get_portfolio_summary(self) -> Dict[str, Any]:
        """Retorna KPIs globales exactos del portafolio."""
        df = self.df
        inv_series = df["inversion_mm_usd"].dropna()
        vida_series = df["vida_util_anos"].dropna()
        tpd_series = df["tasa_procesamiento_tpd"].dropna()

        por_estado = df["estado_aprobacion"].value_counts().to_dict()
        por_tipo = df["tipo_proyecto"].value_counts().to_dict()

        por_region: Dict[str, Dict[str, Any]] = {}
        for reg, grp in df.groupby("region"):
            por_region[str(reg)] = {
                "count": int(len(grp)),
                "inversion_mm_usd": round(float(grp["inversion_mm_usd"].fillna(0).sum()), 2),
            }

        ci_si = int((df["requiere_consulta_indigena"] == True).sum())  # noqa: E712
        ci_no = int((df["requiere_consulta_indigena"] == False).sum())  # noqa: E712
        ci_na = int(df["requiere_consulta_indigena"].isna().sum())

        top5_df = df.sort_values("inversion_mm_usd", ascending=False, na_position="last").head(5)
        top_5 = [
            {
                "proyecto": r["proyecto"],
                "titular_empresa": r["titular_empresa"],
                "region": r["region"],
                "inversion_mm_usd": _safe_float(r["inversion_mm_usd"]),
                "estado_aprobacion": r["estado_aprobacion"],
            }
            for _, r in top5_df.iterrows()
        ]

        inv_total = round(float(inv_series.sum()), 2)
        inv_avg = round(float(inv_series.mean()), 2) if len(inv_series) else 0.0
        vida_avg = round(float(vida_series.mean()), 2) if len(vida_series) else 0.0
        tpd_avg = round(float(tpd_series.mean()), 2) if len(tpd_series) else 0.0

        markdown_summary = (
            f"- **Total de proyectos:** {len(df)}\n"
            f"- **Inversión total declarada:** US$ {inv_total:,.2f} millones ({len(inv_series)} proyectos con dato)\n"
            f"- **Inversión promedio:** US$ {inv_avg:,.2f} millones\n"
            f"- **Vida útil promedio:** {vida_avg:.2f} años ({len(vida_series)} proyectos con dato)\n"
            f"- **Tasa de procesamiento promedio:** {tpd_avg:,.2f} tpd ({len(tpd_series)} proyectos con dato)\n"
            f"- **Estado de aprobación:** " + ", ".join(f"{k}: {v}" for k, v in por_estado.items()) + "\n"
            f"- **Tipo de proyecto:** " + ", ".join(f"{k}: {v}" for k, v in por_tipo.items()) + "\n"
            f"- **Consulta indígena:** Sí: {ci_si}, No: {ci_no}, No especificado: {ci_na}"
        )

        return {
            "total_proyectos": int(len(df)),
            "inversion_total_mm_usd": inv_total,
            "inversion_promedio_mm_usd": inv_avg,
            "proyectos_con_inversion": int(len(inv_series)),
            "vida_util_promedio_anos": vida_avg,
            "tasa_procesamiento_promedio_tpd": tpd_avg,
            "por_estado": {str(k): int(v) for k, v in por_estado.items()},
            "por_tipo": {str(k): int(v) for k, v in por_tipo.items()},
            "por_region": por_region,
            "consulta_indigena": {"si": ci_si, "no": ci_no, "no_especificado": ci_na},
            "top_5_inversion": top_5,
            "markdown_summary": markdown_summary,
        }

    def query_projects(
        self,
        region: Optional[str] = None,
        mineral: Optional[str] = None,
        estado: Optional[str] = None,
        tipo_proyecto: Optional[str] = None,
        consulta_indigena: Optional[Any] = None,
        obra_keyword: Optional[str] = None,
        min_inversion: Optional[float] = None,
        sort_by: str = "inversion_mm_usd",
        ascending: bool = False,
        limit: int = 20,
    ) -> Dict[str, Any]:
        """Filtra, ordena y formatea proyectos de forma determinística."""
        mask = pd.Series(True, index=self.df.index)
        filters_applied: Dict[str, Any] = {}

        if region:
            target = _strip_accents(region)
            mask &= self.df["region"].apply(lambda x: target in _strip_accents(x))
            filters_applied["region"] = region

        if mineral:
            target = _strip_accents(mineral)
            mask &= self.df["minerales_principales"].apply(
                lambda lst: any(target in _strip_accents(m) for m in lst)
            )
            filters_applied["mineral"] = mineral

        if estado:
            target = _strip_accents(estado)
            mask &= self.df["estado_aprobacion"].apply(lambda x: target in _strip_accents(x))
            filters_applied["estado"] = estado

        if tipo_proyecto:
            target = _strip_accents(tipo_proyecto)
            mask &= self.df["tipo_proyecto"].apply(lambda x: target in _strip_accents(x))
            filters_applied["tipo_proyecto"] = tipo_proyecto

        if consulta_indigena is not None:
            ci_bool = _normalize_bool(consulta_indigena)
            if ci_bool is not None:
                mask &= self.df["requiere_consulta_indigena"] == ci_bool
                filters_applied["consulta_indigena"] = ci_bool

        if obra_keyword:
            target = _strip_accents(obra_keyword)
            mask &= self.df["obras_principales"].apply(
                lambda lst: any(target in _strip_accents(o) for o in lst)
            )
            filters_applied["obra_keyword"] = obra_keyword

        if min_inversion is not None:
            try:
                min_inv_val = float(min_inversion)
                mask &= self.df["inversion_mm_usd"].fillna(-1) >= min_inv_val
                filters_applied["min_inversion"] = min_inv_val
            except (TypeError, ValueError):
                pass

        filtered = self.df[mask].copy()
        valid_sort_cols = {
            "inversion_mm_usd",
            "vida_util_anos",
            "tasa_procesamiento_tpd",
            "proyecto",
            "region",
            "estado_aprobacion",
        }
        sort_col = sort_by if sort_by in valid_sort_cols else "inversion_mm_usd"
        filtered = filtered.sort_values(by=sort_col, ascending=ascending, na_position="last")

        total_matched = int(len(filtered))
        inv_total = round(float(filtered["inversion_mm_usd"].fillna(0).sum()), 2)

        capped = filtered.head(max(1, int(limit)))
        records: List[Dict[str, Any]] = []
        chart_data: List[Dict[str, Any]] = []

        for _, row in capped.iterrows():
            inv = _safe_float(row["inversion_mm_usd"])
            rec = {
                "proyecto": row["proyecto"],
                "titular_empresa": row["titular_empresa"],
                "region": row["region"],
                "tipo_proyecto": row["tipo_proyecto"],
                "estado_aprobacion": row["estado_aprobacion"],
                "inversion_mm_usd": inv,
                "vida_util_anos": _safe_float(row["vida_util_anos"], 1),
                "tasa_procesamiento_tpd": _safe_float(row["tasa_procesamiento_tpd"], 1),
                "minerales_principales": row["minerales_principales"],
                "comunas_afectadas": row["comunas_afectadas"],
                "obras_principales": row["obras_principales"],
                "requiere_consulta_indigena": (
                    None if pd.isna(row["requiere_consulta_indigena"])
                    else bool(row["requiere_consulta_indigena"])
                ),
            }
            records.append(rec)
            chart_data.append({
                "label": row["proyecto"],
                "value": inv if inv is not None else 0.0,
                "count": 1,
            })

        md_table = _records_to_markdown(
            records,
            columns=["proyecto", "titular_empresa", "region", "estado_aprobacion", "inversion_mm_usd", "vida_util_anos"],
            headers=["Proyecto", "Titular", "Región", "Estado", "Inversión (MM USD)", "Vida Útil (años)"],
        )

        return {
            "total_matched": total_matched,
            "returned": len(records),
            "filters_applied": filters_applied,
            "inversion_total_mm_usd": inv_total,
            "records": records,
            "markdown_table": md_table,
            "chart_data": chart_data,
        }

    def aggregate_by(
        self,
        group_by: str,
        metric: str = "inversion_mm_usd",
        top_n: int = 15,
    ) -> Dict[str, Any]:
        """Agrupa y agrega métricas determinísticamente por dimensión del portafolio."""
        alias_map = {
            "region": "region",
            "estado": "estado_aprobacion",
            "estado_aprobacion": "estado_aprobacion",
            "tipo": "tipo_proyecto",
            "tipo_proyecto": "tipo_proyecto",
            "titular": "titular_empresa",
            "empresa": "titular_empresa",
            "titular_empresa": "titular_empresa",
            "mineral": "minerales_principales",
            "minerales": "minerales_principales",
            "minerales_principales": "minerales_principales",
            "obra": "obras_principales",
            "obras": "obras_principales",
            "obras_principales": "obras_principales",
            "foco": "focos_ambientales_criticos",
            "foco_ambiental": "focos_ambientales_criticos",
            "focos_ambientales_criticos": "focos_ambientales_criticos",
        }
        col = alias_map.get(_strip_accents(group_by))
        if not col:
            raise ValueError(
                f"Dimensión group_by no soportada: '{group_by}'. "
                "Opciones: region, estado_aprobacion, tipo_proyecto, titular_empresa, mineral, obra, foco_ambiental."
            )

        is_list_col = col in {"minerales_principales", "obras_principales", "focos_ambientales_criticos"}
        work_df = self.df.copy()
        if is_list_col:
            work_df = work_df.explode(col)
            work_df[col] = work_df[col].apply(lambda x: _clean_str(x))
            work_df = work_df.dropna(subset=[col])

        grouped = []
        for key, grp in work_df.groupby(col):
            count = int(grp["proyecto"].nunique())
            inv_sum = round(float(grp["inversion_mm_usd"].fillna(0).sum()), 2)
            inv_mean = _safe_float(grp["inversion_mm_usd"].mean())
            vida_mean = _safe_float(grp["vida_util_anos"].mean())
            tpd_mean = _safe_float(grp["tasa_procesamiento_tpd"].mean())

            if metric == "count":
                primary_val = float(count)
            elif metric == "vida_util_anos":
                primary_val = vida_mean if vida_mean is not None else 0.0
            elif metric == "tasa_procesamiento_tpd":
                primary_val = tpd_mean if tpd_mean is not None else 0.0
            else:
                primary_val = inv_sum

            grouped.append({
                "grupo": str(key),
                "count": count,
                "inversion_total_mm_usd": inv_sum,
                "inversion_promedio_mm_usd": inv_mean,
                "vida_util_promedio_anos": vida_mean,
                "tasa_procesamiento_promedio_tpd": tpd_mean,
                "_primary": primary_val,
            })

        grouped.sort(key=lambda r: (r["_primary"], r["count"]), reverse=True)
        total_groups = len(grouped)
        total_value = round(sum(r["_primary"] for r in grouped), 2)

        top_records = grouped[: max(1, int(top_n))]
        records: List[Dict[str, Any]] = []
        chart_data: List[Dict[str, Any]] = []

        for r in top_records:
            share = round((r["_primary"] / total_value * 100), 2) if total_value > 0 else 0.0
            rec = {
                "grupo": r["grupo"],
                "proyectos": r["count"],
                "inversion_total_mm_usd": r["inversion_total_mm_usd"],
                "inversion_promedio_mm_usd": r["inversion_promedio_mm_usd"],
                "participacion_pct": share,
            }
            if metric == "vida_util_anos":
                rec["vida_util_promedio_anos"] = r["vida_util_promedio_anos"]
            elif metric == "tasa_procesamiento_tpd":
                rec["tasa_procesamiento_promedio_tpd"] = r["tasa_procesamiento_promedio_tpd"]
            records.append(rec)
            chart_data.append({
                "label": r["grupo"],
                "value": round(float(r["_primary"]), 2),
                "count": r["count"],
            })

        md_table = _records_to_markdown(
            records,
            columns=["grupo", "proyectos", "inversion_total_mm_usd", "participacion_pct"],
            headers=["Grupo", "Proyectos", "Inversión Total (MM USD)", "Participación (%)"],
        )

        return {
            "group_by": group_by,
            "metric": metric,
            "total_groups": total_groups,
            "total_value": total_value,
            "records": records,
            "markdown_table": md_table,
            "chart_data": chart_data,
        }

    def compare_projects(self, project_names: List[str]) -> Dict[str, Any]:
        """Compara proyectos lado a lado de forma determinística."""
        all_names = self.df["proyecto"].tolist()
        norm_to_exact = {_strip_accents(n): n for n in all_names}

        matched_names: List[str] = []
        not_found: List[str] = []

        for req in project_names:
            req_norm = _strip_accents(req)
            if not req_norm:
                continue
            found = norm_to_exact.get(req_norm)
            if not found:
                # Substring match
                candidates = [n for n in all_names if req_norm in _strip_accents(n)]
                if not candidates:
                    candidates = [n for n in all_names if _strip_accents(n) in req_norm]
                if candidates:
                    found = sorted(candidates, key=len)[0]
            if found:
                if found not in matched_names:
                    matched_names.append(found)
            else:
                not_found.append(req)

        sub_df = self.df[self.df["proyecto"].isin(matched_names)]
        records: List[Dict[str, Any]] = []
        chart_data: List[Dict[str, Any]] = []

        for name in matched_names:
            row = sub_df[sub_df["proyecto"] == name].iloc[0]
            inv = _safe_float(row["inversion_mm_usd"])
            records.append({
                "proyecto": row["proyecto"],
                "titular_empresa": row["titular_empresa"],
                "region": row["region"],
                "tipo_proyecto": row["tipo_proyecto"],
                "estado_aprobacion": row["estado_aprobacion"],
                "inversion_mm_usd": inv,
                "vida_util_anos": _safe_float(row["vida_util_anos"], 1),
                "tasa_procesamiento_tpd": _safe_float(row["tasa_procesamiento_tpd"], 1),
                "minerales_principales": row["minerales_principales"],
                "comunas_afectadas": row["comunas_afectadas"],
                "obras_principales": row["obras_principales"],
                "focos_ambientales_criticos": row["focos_ambientales_criticos"],
                "requiere_consulta_indigena": (
                    None if pd.isna(row["requiere_consulta_indigena"])
                    else bool(row["requiere_consulta_indigena"])
                ),
            })
            chart_data.append({
                "label": row["proyecto"],
                "value": inv if inv is not None else 0.0,
                "count": 1,
            })

        md_table = _records_to_markdown(
            records,
            columns=[
                "proyecto",
                "titular_empresa",
                "region",
                "estado_aprobacion",
                "inversion_mm_usd",
                "vida_util_anos",
                "tasa_procesamiento_tpd",
                "requiere_consulta_indigena",
            ],
            headers=[
                "Proyecto",
                "Titular",
                "Región",
                "Estado",
                "Inversión (MM USD)",
                "Vida Útil (años)",
                "Tasa (tpd)",
                "Consulta Indígena",
            ],
        )

        return {
            "requested": project_names,
            "matched_projects": matched_names,
            "not_found": not_found,
            "records": records,
            "markdown_table": md_table,
            "chart_data": chart_data,
        }
