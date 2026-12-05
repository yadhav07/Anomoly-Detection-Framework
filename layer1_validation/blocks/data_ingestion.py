"""Layer 1: Data Ingestion & Compact Profiling Block.

Handles safe dataset loading (CSV, TSV, TXT, Excel, Parquet, bytes, or DataFrame),
preserves an untouched original dataset alongside a separate working copy, and
generates compact metadata profiles suitable as context for LLM reasoning without
transmitting full raw datasets.
"""

from __future__ import annotations

import io
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

_PII_NAME_PATTERNS = re.compile(
    r"(name|email|e_mail|phone|mobile|tel|ssn|social_security|passport|address|zip|postal|password|secret|token|ip_addr|credit_card|card_no|iban)",
    re.IGNORECASE,
)


def _read_delimited_bytes(raw: bytes) -> pd.DataFrame:
    """Parse delimited text bytes across common encodings and separators."""
    last_err: Optional[Exception] = None
    for enc in ("utf-8-sig", "utf-8", "cp1252", "latin1"):
        for sep in (None, ",", ";", "\t", "|"):
            try:
                kwargs: Dict[str, Any] = {"encoding": enc}
                if sep is None:
                    kwargs.update({"sep": None, "engine": "python"})
                else:
                    kwargs["sep"] = sep
                df = pd.read_csv(io.BytesIO(raw), **kwargs)
                if df.shape[1] == 1 and sep in (",", None):
                    first_cell = str(df.iloc[0, 0]) if not df.empty else ""
                    hdr = str(df.columns[0])
                    if ";" in hdr or ";" in first_cell or "\t" in hdr:
                        continue
                if df.shape[1] >= 1:
                    return df
            except Exception as exc:
                last_err = exc
    raise ValueError(f"Unable to parse delimited text file: {last_err}")


def _is_excel_magic(raw: bytes) -> bool:
    return raw[:4] in (b"\xd0\xcf\x11\xe0", b"PK\x03\x04")


def ingest_dataset(
    source: Union[pd.DataFrame, str, Path, bytes, Any],
    dataset_name: Optional[str] = None,
    sheet_name: Union[str, int] = 0,
) -> Dict[str, Any]:
    """Ingest a dataset from a DataFrame, file path, bytes, or file-like upload.

    Always preserves an unmodified ``original_df`` and creates a separate
    ``working_df`` copy for any downstream validation or cleaning.
    """
    if source is None:
        raise ValueError("No dataset source provided.")

    source_type = "dataframe"
    resolved_name = dataset_name or "uploaded_dataset"
    file_size_bytes: Optional[int] = None

    if isinstance(source, pd.DataFrame):
        df = source.copy(deep=True)
    elif isinstance(source, (str, Path)):
        path = Path(source)
        if not path.exists():
            raise FileNotFoundError(f"Dataset file not found: {path}")
        resolved_name = dataset_name or path.name
        file_size_bytes = path.stat().st_size
        suffix = path.suffix.lower()
        raw = path.read_bytes()
        df, source_type = _parse_bytes_by_name(raw, resolved_name, suffix, sheet_name)
    elif isinstance(source, (bytes, bytearray)):
        raw = bytes(source)
        file_size_bytes = len(raw)
        suffix = Path(resolved_name).suffix.lower()
        df, source_type = _parse_bytes_by_name(raw, resolved_name, suffix, sheet_name)
    elif hasattr(source, "read"):
        resolved_name = dataset_name or str(getattr(source, "name", "uploaded_file"))
        if hasattr(source, "seek"):
            source.seek(0)
        raw = source.read()
        if hasattr(source, "seek"):
            source.seek(0)
        if isinstance(raw, str):
            raw = raw.encode("utf-8")
        file_size_bytes = len(raw)
        suffix = Path(resolved_name).suffix.lower()
        df, source_type = _parse_bytes_by_name(raw, resolved_name, suffix, sheet_name)
    else:
        raise TypeError(f"Unsupported dataset source type: {type(source).__name__}")

    df.columns = [str(c) for c in df.columns]
    original_df = df.copy(deep=True)
    working_df = df.copy(deep=True)

    metadata = compute_dataset_metadata(original_df)
    metadata["dataset_name"] = resolved_name
    metadata["source_type"] = source_type
    metadata["file_size_bytes"] = file_size_bytes

    return {
        "dataset_name": resolved_name,
        "source_type": source_type,
        "file_size_bytes": file_size_bytes,
        "original_df": original_df,
        "working_df": working_df,
        "metadata": metadata,
    }


def _parse_bytes_by_name(
    raw: bytes,
    name: str,
    suffix: str,
    sheet_name: Union[str, int] = 0,
) -> Tuple[pd.DataFrame, str]:
    if suffix == ".parquet" or raw[:4] == b"PAR1":
        return pd.read_parquet(io.BytesIO(raw)), "parquet"
    if suffix in (".xls", ".xlsx") or _is_excel_magic(raw):
        try:
            return pd.read_excel(io.BytesIO(raw), sheet_name=sheet_name), "excel"
        except Exception:
            if not _is_excel_magic(raw):
                return _read_delimited_bytes(raw), "delimited"
            raise
    return _read_delimited_bytes(raw), "csv"


def _find_duplicate_column_names(columns: List[str]) -> List[str]:
    seen: Dict[str, int] = {}
    dups: List[str] = []
    for col in columns:
        seen[col] = seen.get(col, 0) + 1
        if seen[col] == 2:
            dups.append(col)
    return dups


def _infer_semantic_hint(series: pd.Series, col_name: str) -> str:
    """Provide a lightweight deterministic type hint for LLM context."""
    dtype = series.dtype
    if pd.api.types.is_bool_dtype(dtype):
        return "boolean"
    if pd.api.types.is_datetime64_any_dtype(dtype):
        return "datetime"
    if pd.api.types.is_numeric_dtype(dtype):
        non_null = series.dropna()
        if len(non_null) > 0 and non_null.nunique() == 2:
            return "numeric_binary"
        return "numeric"

    non_null = series.dropna().astype(str).str.strip()
    if non_null.empty:
        return "empty"

    sample = non_null.head(100)
    num_parsed = pd.to_numeric(sample.str.replace(r"[,$]", "", regex=True), errors="coerce")
    if float(num_parsed.notna().mean()) >= 0.85:
        return "numeric_string"

    dt_parsed = pd.to_datetime(sample, errors="coerce", format="mixed")
    if float(dt_parsed.notna().mean()) >= 0.8:
        return "datetime_string"

    avg_len = float(sample.str.len().mean())
    uniq_ratio = float(non_null.nunique() / max(len(non_null), 1))
    if avg_len > 40 or (uniq_ratio > 0.85 and non_null.nunique() > 30):
        return "text_or_identifier"
    if _PII_NAME_PATTERNS.search(str(col_name)):
        return "pii_or_identifier"
    return "categorical"


def compute_dataset_metadata(df: pd.DataFrame) -> Dict[str, Any]:
    """Compute deterministic structural metadata for a DataFrame."""
    n_rows, n_cols = df.shape
    col_names = [str(c) for c in df.columns]
    dup_col_names = _find_duplicate_column_names(col_names)

    try:
        dup_rows = int(df.duplicated().sum()) if n_rows > 0 and not dup_col_names else 0
    except Exception:
        dup_rows = 0

    total_cells = max(n_rows * n_cols, 1)
    total_missing = int(df.isna().sum().sum()) if n_rows > 0 and n_cols > 0 else 0
    missing_ratio = float(total_missing / total_cells) if n_rows > 0 and n_cols > 0 else 0.0
    memory_mb = float(df.memory_usage(deep=True).sum() / (1024 * 1024)) if n_cols > 0 else 0.0

    # Safely support duplicate column names by indexing via iloc
    column_types: Dict[str, str] = {}
    for idx, col in enumerate(col_names):
        if col not in column_types:
            column_types[col] = str(df.iloc[:, idx].dtype)

    return {
        "row_count": int(n_rows),
        "column_count": int(n_cols),
        "columns": col_names,
        "column_types": column_types,
        "missing_count": total_missing,
        "missing_ratio": round(missing_ratio, 6),
        "duplicate_row_count": dup_rows,
        "duplicate_column_names": dup_col_names,
        "memory_usage_mb": round(memory_mb, 4),
    }


def build_llm_dataset_context(
    df: pd.DataFrame,
    dataset_name: str = "uploaded_dataset",
    max_cols: int = 40,
    sample_values_per_col: int = 5,
) -> Dict[str, Any]:
    """Build a compact, PII-safe metadata + profiling context for LLM prompts.

    Never includes bulk rows from the dataset so large files stay fast and bounded.
    """
    n_rows, n_cols = df.shape
    metadata = compute_dataset_metadata(df)
    columns_summary: List[Dict[str, Any]] = []

    for idx in range(min(n_cols, max_cols)):
        col_name = str(df.columns[idx])
        series = df.iloc[:, idx]
        non_null = series.dropna()
        null_count = int(series.isna().sum())
        uniq_count = int(non_null.nunique()) if len(non_null) > 0 else 0
        semantic_hint = _infer_semantic_hint(series, col_name)
        is_pii_like = bool(_PII_NAME_PATTERNS.search(col_name))

        col_info: Dict[str, Any] = {
            "name": col_name,
            "dtype": str(series.dtype),
            "semantic_hint": semantic_hint,
            "null_count": null_count,
            "null_pct": round((null_count / max(n_rows, 1)) * 100, 2),
            "unique_count": uniq_count,
            "unique_ratio": round(uniq_count / max(len(non_null), 1), 4) if len(non_null) > 0 else 0.0,
        }

        if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
            arr = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)
            inf_cnt = int(np.isinf(arr).sum())
            finite_vals = arr[np.isfinite(arr)]
            col_info["inf_count"] = inf_cnt
            if finite_vals.size > 0:
                col_info.update(
                    {
                        "min": round(float(np.min(finite_vals)), 4),
                        "max": round(float(np.max(finite_vals)), 4),
                        "mean": round(float(np.mean(finite_vals)), 4),
                        "std": round(float(np.std(finite_vals)), 4),
                    }
                )
        if is_pii_like:
            col_info["sample_values"] = ["[REDACTED_PII]"]
        else:
            samples = [str(v)[:60] for v in non_null.unique()[:sample_values_per_col]]
            col_info["sample_values"] = samples

        columns_summary.append(col_info)

    return {
        "dataset_name": dataset_name,
        "row_count": int(n_rows),
        "column_count": int(n_cols),
        "truncated_columns": max(0, n_cols - max_cols),
        "missing_ratio": metadata["missing_ratio"],
        "duplicate_row_count": metadata["duplicate_row_count"],
        "duplicate_column_names": metadata["duplicate_column_names"],
        "columns": columns_summary,
    }


__all__ = [
    "ingest_dataset",
    "compute_dataset_metadata",
    "build_llm_dataset_context",
]