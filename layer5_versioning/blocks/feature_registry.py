"""Layer 5: Feature Registry.

Lightweight feature store backed by compressed Parquet feature columns and a
JSON/YAML metadata catalog. Supports feature registration with versioning,
statistical profiling, NaN handling & scaling metadata, fast retrieval for
training (`get_features`), and deterministic serving transformations
(`apply_transformations`) to eliminate training-serving skew.
"""

from __future__ import annotations

import ast
import json
import os
import re
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable

import numpy as np
import pandas as pd
import polars as pl
import yaml

from .security import compute_md5_dataframe, lock_file_readonly, unlock_file_writable


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _safe_eval_expression(df: pd.DataFrame, expr: str) -> pd.Series:
    """Safely evaluate arithmetic feature expressions over DataFrame columns.

    Supports +, -, *, /, //, %, **, unary +/-, abs(...), parentheses, numeric literals,
    backtick-quoted column names (e.g. `` `Reason for absence` ``), and exact unquoted
    column names (including names with spaces or punctuation).
    """
    alias_to_col: dict[str, Any] = {}
    counter = 0

    def _next_alias(col_name: Any) -> str:
        nonlocal counter
        alias = f"__col_{counter}__"
        counter += 1
        alias_to_col[alias] = col_name
        return alias

    rewritten = str(expr).strip()

    # 1. Replace explicit backtick-quoted column names first: `Work load Average/day `
    def _replace_backtick(match: re.Match[str]) -> str:
        col_name = match.group(1)
        if col_name not in df.columns:
            raise KeyError(f"Dependency column {col_name!r} missing from input DataFrame")
        return _next_alias(col_name)

    rewritten = re.sub(r"`([^`]+)`", _replace_backtick, rewritten)

    # 2. Replace unquoted non-identifier column names (longest match first) so columns
    # with spaces, slashes, parens, hyphens, etc. evaluate cleanly via Python AST.
    non_ident_cols = sorted(
        [c for c in df.columns if not (isinstance(c, str) and c.isidentifier())],
        key=lambda c: len(str(c)),
        reverse=True,
    )
    for col_name in non_ident_cols:
        col_str = str(col_name)
        if col_str and col_str in rewritten:
            pattern = re.compile(rf"(?<![A-Za-z0-9_]){re.escape(col_str)}(?![A-Za-z0-9_])")
            if pattern.search(rewritten):
                alias = _next_alias(col_name)
                rewritten = pattern.sub(alias, rewritten)

    tree = ast.parse(rewritten, mode="eval")
    allowed_binops = (
        ast.Add,
        ast.Sub,
        ast.Mult,
        ast.Div,
        ast.FloorDiv,
        ast.Mod,
        ast.Pow,
    )
    allowed_unary = (ast.UAdd, ast.USub)

    def _eval(node: ast.AST) -> Any:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.Name):
            if node.id in alias_to_col:
                return pd.to_numeric(df[alias_to_col[node.id]], errors="coerce")
            if node.id not in df.columns:
                raise KeyError(f"Dependency column {node.id!r} missing from input DataFrame")
            return pd.to_numeric(df[node.id], errors="coerce")
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "abs"
            and len(node.args) == 1
            and not node.keywords
        ):
            return abs(_eval(node.args[0]))
        if isinstance(node, ast.BinOp) and isinstance(node.op, allowed_binops):
            left = _eval(node.left)
            right = _eval(node.right)
            if isinstance(node.op, ast.Add):
                return left + right
            if isinstance(node.op, ast.Sub):
                return left - right
            if isinstance(node.op, ast.Mult):
                return left * right
            if isinstance(node.op, ast.Div):
                return left / right
            if isinstance(node.op, ast.FloorDiv):
                return left // right
            if isinstance(node.op, ast.Mod):
                return left % right
            if isinstance(node.op, ast.Pow):
                return left ** right
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, allowed_unary):
            val = _eval(node.operand)
            return +val if isinstance(node.op, ast.UAdd) else -val
        raise ValueError(f"Unsupported expression construct in feature definition: {ast.dump(node)}")

    result = _eval(tree)
    if not isinstance(result, pd.Series):
        return pd.Series(result, index=df.index)
    return result


class FeatureRegistryClient:
    """Centralized lightweight feature store using Parquet + YAML/JSON catalog."""

    def __init__(
        self,
        registry_dir: str | os.PathLike[str] = "feature_registry",
        catalog_format: str = "yaml",
        compression: str = "snappy",
        lock_readonly: bool = False,
    ) -> None:
        if catalog_format not in ("yaml", "json"):
            raise ValueError("catalog_format must be 'yaml' or 'json'")
        self.base_dir = Path(registry_dir)
        self.data_dir = self.base_dir / "data"
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.catalog_format = catalog_format
        self.compression = compression
        self.lock_readonly = lock_readonly
        self.catalog_path = self.base_dir / f"catalog.{catalog_format}"
        self._custom_transforms: dict[str, Callable[[pd.DataFrame], pd.Series]] = {}
        self._load_catalog()

    def _load_catalog(self) -> dict[str, Any]:
        if not self.catalog_path.exists():
            self._catalog: dict[str, Any] = {"features": {}, "updated_at": _utc_now_iso()}
            self._save_catalog()
            return self._catalog

        with self.catalog_path.open("r", encoding="utf-8") as fh:
            if self.catalog_format == "yaml":
                loaded = yaml.safe_load(fh) or {}
            else:
                loaded = json.load(fh)
        loaded.setdefault("features", {})
        self._catalog = loaded
        return self._catalog

    def _save_catalog(self) -> None:
        self._catalog["updated_at"] = _utc_now_iso()
        fd, tmp_name = tempfile.mkstemp(
            dir=str(self.base_dir),
            prefix=".catalog_",
            suffix=f".{self.catalog_format}",
        )
        os.close(fd)
        tmp_path = Path(tmp_name)
        try:
            with tmp_path.open("w", encoding="utf-8") as fh:
                if self.catalog_format == "yaml":
                    yaml.safe_dump(self._catalog, fh, sort_keys=False)
                else:
                    json.dump(self._catalog, fh, indent=2, default=str)
            for attempt in range(5):
                try:
                    os.replace(tmp_path, self.catalog_path)
                    break
                except PermissionError:
                    if attempt == 4:
                        raise
                    time.sleep(0.05)
        except Exception:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            raise

    @staticmethod
    def _compute_stats(series: pd.Series) -> dict[str, Any]:
        stats: dict[str, Any] = {
            "count": int(series.shape[0]),
            "null_count": int(series.isna().sum()),
            "dtype": str(series.dtype),
        }
        if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
            clean = series.dropna().astype(float)
            if len(clean) > 0:
                stats.update(
                    {
                        "mean": float(clean.mean()),
                        "std": float(clean.std(ddof=0)),
                        "min": float(clean.min()),
                        "max": float(clean.max()),
                        "median": float(clean.median()),
                    }
                )
        else:
            modes = series.dropna().mode()
            if len(modes) > 0:
                stats["mode"] = str(modes.iloc[0])
            stats["nunique"] = int(series.nunique(dropna=True))
        return stats

    @staticmethod
    def _fit_nan_and_scaling(
        series: pd.Series,
        nan_strategy: str | dict[str, Any] | None,
        scaling: str | dict[str, Any] | None,
        stats: dict[str, Any],
    ) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
        nan_cfg: dict[str, Any] | None = None
        if isinstance(nan_strategy, dict):
            nan_cfg = dict(nan_strategy)
        elif isinstance(nan_strategy, str):
            fill_val: Any = 0
            if nan_strategy == "mean":
                fill_val = stats.get("mean", 0.0)
            elif nan_strategy == "median":
                fill_val = stats.get("median", 0.0)
            elif nan_strategy == "mode":
                fill_val = stats.get("mode", "")
            elif nan_strategy == "zero":
                fill_val = 0
            nan_cfg = {"strategy": nan_strategy, "fill_value": fill_val}

        scale_cfg: dict[str, Any] | None = None
        if isinstance(scaling, dict):
            scale_cfg = dict(scaling)
        elif isinstance(scaling, str):
            if scaling == "standard":
                std = stats.get("std", 1.0) or 1.0
                scale_cfg = {
                    "strategy": "standard",
                    "mean": stats.get("mean", 0.0),
                    "std": std,
                }
            elif scaling == "minmax":
                mn = stats.get("min", 0.0)
                mx = stats.get("max", 1.0)
                span = (mx - mn) if (mx - mn) != 0 else 1.0
                scale_cfg = {"strategy": "minmax", "min": mn, "span": span}
            else:
                raise ValueError(f"Unsupported scaling strategy: {scaling!r}")
        return nan_cfg, scale_cfg

    def register_feature(
        self,
        name: str,
        data: pd.Series | pd.DataFrame,
        definition: str,
        dependencies: Iterable[str] | None = None,
        id_column: str | None = None,
        nan_strategy: str | dict[str, Any] | None = None,
        scaling: str | dict[str, Any] | None = None,
        version: str | None = None,
        description: str = "",
        transform_fn: Callable[[pd.DataFrame], pd.Series] | None = None,
    ) -> dict[str, Any]:
        """Register an engineered feature column, its metadata, and Parquet data."""
        if isinstance(data, pd.DataFrame):
            if name not in data.columns:
                raise KeyError(f"Column {name!r} not found in provided DataFrame")
            series = data[name].copy()
            if id_column and id_column in data.columns:
                out_df = pd.DataFrame({id_column: data[id_column], name: series})
            else:
                out_df = pd.DataFrame({"_row_id": data.index, name: series})
                id_column = "_row_id"
        else:
            series = data.copy()
            series.name = name
            out_df = pd.DataFrame({"_row_id": series.index, name: series})
            id_column = "_row_id"

        feat_entry = self._catalog["features"].setdefault(
            name, {"latest_version": None, "versions": {}}
        )
        if version is None:
            next_idx = len(feat_entry["versions"]) + 1
            version = f"v{next_idx}"

        stats = self._compute_stats(series)
        nan_cfg, scale_cfg = self._fit_nan_and_scaling(series, nan_strategy, scaling, stats)

        safe_file_stem = re.sub(r"[^A-Za-z0-9._-]+", "_", str(name)).strip("._-") or "feature"
        parquet_path = self.data_dir / f"{safe_file_stem}__{version}.parquet"
        if parquet_path.exists():
            unlock_file_writable(parquet_path)
        out_df.to_parquet(parquet_path, index=False, compression=self.compression)
        if self.lock_readonly:
            lock_file_readonly(parquet_path)

        metadata = {
            "name": name,
            "version": version,
            "definition": definition,
            "description": description,
            "dependencies": list(dependencies or []),
            "id_column": id_column,
            "dtype": str(series.dtype),
            "nan_rules": nan_cfg,
            "scaling_factors": scale_cfg,
            "statistics": stats,
            "parquet_path": str(parquet_path),
            "data_md5": compute_md5_dataframe(out_df),
            "created_at": _utc_now_iso(),
        }
        feat_entry["versions"][version] = metadata
        feat_entry["latest_version"] = version
        self._save_catalog()

        if transform_fn is not None:
            self._custom_transforms[f"{name}:{version}"] = transform_fn
            self._custom_transforms[name] = transform_fn

        return metadata

    def register_dataframe_features(
        self,
        df: pd.DataFrame,
        definitions: dict[str, str],
        dependencies_map: dict[str, list[str]] | None = None,
        id_column: str | None = None,
        nan_strategy: str | dict[str, Any] | None = None,
        scaling: str | dict[str, Any] | None = None,
    ) -> dict[str, dict[str, Any]]:
        """Batch-register multiple engineered features from a DataFrame."""
        registered: dict[str, dict[str, Any]] = {}
        deps_map = dependencies_map or {}
        for feat_name, expr in definitions.items():
            registered[feat_name] = self.register_feature(
                name=feat_name,
                data=df,
                definition=expr,
                dependencies=deps_map.get(feat_name, []),
                id_column=id_column,
                nan_strategy=nan_strategy,
                scaling=scaling,
            )
        return registered

    def get_metadata(self, name: str, version: str | None = None) -> dict[str, Any]:
        """Retrieve catalog metadata for a feature (latest version by default)."""
        feat_entry = self._catalog["features"].get(name)
        if not feat_entry:
            raise KeyError(f"Feature {name!r} is not registered")
        target_ver = version or feat_entry.get("latest_version")
        if not target_ver or target_ver not in feat_entry["versions"]:
            raise KeyError(f"Version {target_ver!r} not found for feature {name!r}")
        return feat_entry["versions"][target_ver]

    def list_features(self) -> list[dict[str, Any]]:
        """List all registered features and their latest versions."""
        items: list[dict[str, Any]] = []
        for name, entry in self._catalog["features"].items():
            latest = entry.get("latest_version")
            meta = entry["versions"].get(latest, {}) if latest else {}
            items.append(
                {
                    "name": name,
                    "latest_version": latest,
                    "available_versions": list(entry["versions"].keys()),
                    "dtype": meta.get("dtype"),
                    "definition": meta.get("definition"),
                }
            )
        return items

    def get_features(
        self,
        feature_names_list: Iterable[str],
        versions: dict[str, str] | None = None,
        as_polars: bool = False,
    ) -> pd.DataFrame | pl.DataFrame:
        """Retrieve registered features and merge them into a single training DataFrame."""
        names = list(feature_names_list)
        if not names:
            return pl.DataFrame() if as_polars else pd.DataFrame()

        version_map = versions or {}
        merged: pd.DataFrame | None = None
        join_col: str | None = None

        for feat_name in names:
            meta = self.get_metadata(feat_name, version_map.get(feat_name))
            pq_path = Path(meta["parquet_path"])
            if not pq_path.exists():
                raise FileNotFoundError(f"Feature parquet missing: {pq_path}")
            col_df = pd.read_parquet(pq_path)
            id_col = meta["id_column"]
            if merged is None:
                merged = col_df
                join_col = id_col
            else:
                if join_col == id_col:
                    merged = merged.merge(col_df, on=join_col, how="inner")
                else:
                    merged[feat_name] = col_df[feat_name].values

        assert merged is not None
        if join_col == "_row_id":
            merged = merged.set_index("_row_id")
            merged.index.name = None

        return pl.from_pandas(merged) if as_polars else merged

    def apply_transformations(
        self,
        raw_df: pd.DataFrame,
        feature_names_list: Iterable[str],
        versions: dict[str, str] | None = None,
        include_raw: bool = False,
    ) -> pd.DataFrame:
        """Apply registered feature transformations & NaN/scaling rules to inference data."""
        version_map = versions or {}
        out = raw_df.copy() if include_raw else pd.DataFrame(index=raw_df.index)

        for feat_name in feature_names_list:
            ver = version_map.get(feat_name)
            meta = self.get_metadata(feat_name, ver)
            resolved_ver = meta["version"]
            key = f"{feat_name}:{resolved_ver}"

            if key in self._custom_transforms:
                series = self._custom_transforms[key](raw_df)
            elif feat_name in self._custom_transforms:
                series = self._custom_transforms[feat_name](raw_df)
            else:
                series = _safe_eval_expression(raw_df, meta["definition"])

            nan_rules = meta.get("nan_rules")
            if nan_rules and "fill_value" in nan_rules:
                series = series.fillna(nan_rules["fill_value"])

            scale_cfg = meta.get("scaling_factors")
            if scale_cfg:
                strat = scale_cfg.get("strategy")
                if strat == "standard":
                    std = scale_cfg.get("std", 1.0) or 1.0
                    series = (series - scale_cfg.get("mean", 0.0)) / std
                elif strat == "minmax":
                    span = scale_cfg.get("span", 1.0) or 1.0
                    series = (series - scale_cfg.get("min", 0.0)) / span

            out[feat_name] = series
        return out


FeatureRegistry = FeatureRegistryClient
