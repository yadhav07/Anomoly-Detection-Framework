"""PandasAI-compatible Natural Language EDA Copilot for Layer 2.

Supports:
1. Optional native `pandasai` SmartDataframe if installed in Python <=3.11.
2. Python 3.13-safe AST-sandboxed LLM Pandas Code Generator (Gemini Free API / Ollama).
3. Instant Deterministic Rule-Based NL-to-Pandas & Plotly fallback (zero API key required).
"""

from __future__ import annotations

import ast
import os
import re
from typing import Any, Literal, Optional

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from pydantic import BaseModel, Field

from .eda_agent import compute_correlations, detect_outliers

try:
    import pandasai as pai  # type: ignore[import-not-found]
    PANDASAI_AVAILABLE = True
except ImportError:
    PANDASAI_AVAILABLE = False


class _EDACopilotPlan(BaseModel):
    answer_summary: str = ""
    pandas_code: str = Field(
        default="result = df.describe().T.reset_index()",
        description="Safe single/multi-line pandas code using df, pd, np that assigns output to `result`.",
    )
    chart_type: Literal["none", "bar", "histogram", "scatter", "box", "line"] = "none"
    x_col: Optional[str] = None
    y_col: Optional[str] = None
    color_col: Optional[str] = None
    chart_title: str = "EDA Copilot Visual"


# Disallowed AST nodes / names for safe sandboxed pandas execution
_FORBIDDEN_NAMES = {
    "__import__",
    "eval",
    "exec",
    "compile",
    "open",
    "input",
    "os",
    "sys",
    "subprocess",
    "shutil",
    "pathlib",
    "globals",
    "locals",
    "vars",
    "dir",
    "getattr",
    "setattr",
    "delattr",
}


def _validate_safe_ast(code: str) -> None:
    """Reject imports, dunder access, and unsafe builtins before executing pandas code."""
    tree = ast.parse(code, mode="exec")
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom, ast.Global, ast.Nonlocal)):
            raise ValueError("Imports and global statements are blocked in EDA Copilot sandbox.")
        if isinstance(node, ast.Name) and (node.id in _FORBIDDEN_NAMES or node.id.startswith("__")):
            raise ValueError(f"Blocked identifier in EDA Copilot sandbox: {node.id}")
        if isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            raise ValueError(f"Blocked dunder attribute access: {node.attr}")


def _safe_exec_pandas(code: str, df: pd.DataFrame) -> Any:
    """Execute validated pandas snippet against a copy of df and return `result`."""
    _validate_safe_ast(code)
    safe_globals: dict[str, Any] = {
        "__builtins__": {
            "len": len,
            "min": min,
            "max": max,
            "sum": sum,
            "round": round,
            "abs": abs,
            "sorted": sorted,
            "list": list,
            "dict": dict,
            "tuple": tuple,
            "set": set,
            "int": int,
            "float": float,
            "str": str,
            "bool": bool,
            "range": range,
            "enumerate": enumerate,
            "zip": zip,
        },
        "pd": pd,
        "np": np,
    }
    local_ns: dict[str, Any] = {"df": df.copy(), "result": None}
    exec(compile(code, "<eda_copilot>", "exec"), safe_globals, local_ns)  # noqa: S102
    res = local_ns.get("result")
    if isinstance(res, pd.Series):
        return res.reset_index()
    return res


def _build_plotly_chart(
    df: pd.DataFrame,
    chart_type: str,
    x_col: Optional[str],
    y_col: Optional[str],
    color_col: Optional[str],
    title: str,
) -> Optional[go.Figure]:
    """Create a clean Plotly figure when columns exist in df."""
    if chart_type == "none":
        return None
    valid_color = color_col if (color_col and color_col in df.columns) else None
    color_arg: Any = valid_color
    work = df.sample(n=10_000, random_state=42) if len(df) > 10_000 else df.copy()
    if valid_color and work[valid_color].nunique(dropna=True) <= 10:
        work[valid_color] = work[valid_color].astype(str)
    elif valid_color:
        color_arg = None

    try:
        if chart_type == "histogram" and x_col and x_col in work.columns:
            fig = px.histogram(work, x=x_col, color=color_arg, title=title, barmode="overlay", opacity=0.8)
        elif chart_type == "scatter" and x_col in work.columns and y_col in work.columns:
            fig = px.scatter(work, x=x_col, y=y_col, color=color_arg, title=title, opacity=0.82)
        elif chart_type == "box" and y_col and y_col in work.columns:
            fig = px.box(work, x=color_arg, y=y_col, color=color_arg, title=title)
        elif chart_type == "bar" and x_col and x_col in work.columns:
            if y_col and y_col in work.columns:
                fig = px.bar(work.head(20), x=x_col, y=y_col, color=color_arg, title=title)
            else:
                vc = work[x_col].astype(str).value_counts().head(15).reset_index()
                vc.columns = [x_col, "count"]
                fig = px.bar(vc, x=x_col, y="count", title=title)
        elif chart_type == "line" and y_col and y_col in work.columns:
            fig = px.line(work.head(300), x=x_col if (x_col and x_col in work.columns) else None, y=y_col, title=title)
        else:
            return None
        fig.update_layout(
            height=340,
            margin=dict(l=12, r=16, t=42, b=24),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
        )
        return fig
    except Exception:
        return None


def _match_columns_in_query(query: str, df: pd.DataFrame) -> list[str]:
    """Find dataset columns referenced in a natural-language query."""
    q_low = query.lower()
    hits: list[str] = []
    # Match longest column names first so 'feature_10' wins over 'feature_1'
    for col in sorted(df.columns, key=lambda c: len(str(c)), reverse=True):
        c_low = str(col).lower()
        if re.search(rf"(?<![a-z0-9_]){re.escape(c_low)}(?![a-z0-9_])", q_low):
            hits.append(str(col))
    return hits


class SmartEDACopilot:
    """PandasAI-style conversational EDA Copilot for Layer 2 (`copilot.chat(query)`)."""

    def __init__(
        self,
        df: pd.DataFrame,
        target_col: Optional[str] = None,
        agent_mode: Literal["rule_based", "ollama", "gemini"] = "rule_based",
        llm_model: Optional[str] = None,
        api_key: Optional[str] = None,
    ) -> None:
        self.df = df
        self.target_col = target_col if (target_col and target_col in df.columns) else None
        self.agent_mode = agent_mode
        self.llm_model = llm_model
        self.api_key = api_key

    def _try_llm_plan(self, query: str) -> tuple[Optional[_EDACopilotPlan], Optional[str]]:
        if self.agent_mode == "rule_based":
            return None, None
        try:
            if self.agent_mode == "ollama":
                from langchain_ollama import ChatOllama

                llm: Any = ChatOllama(model=self.llm_model or "llama3.2", temperature=0.0)
            elif self.agent_mode == "gemini":
                from langchain_google_genai import ChatGoogleGenerativeAI

                key = self.api_key or os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")
                if not key:
                    return None, "No Gemini API key set — answered via Instant Rule EDA Engine."
                llm = ChatGoogleGenerativeAI(
                    model=self.llm_model or "gemini-2.5-flash",
                    google_api_key=key,
                    temperature=0.0,
                )
            else:
                return None, None

            schema_summary = {
                "rows": int(len(self.df)),
                "columns": {str(c): str(self.df[c].dtype) for c in self.df.columns[:30]},
                "target_col": self.target_col,
                "numeric_cols": [str(c) for c in self.df.select_dtypes(include=[np.number]).columns[:20]],
            }
            prompt = (
                "You are a PandasAI EDA Copilot.\n"
                "Given the dataset schema and user question, write safe pandas code using ONLY `df`, `pd`, `np` "
                "(no imports, no file I/O) that assigns a summary DataFrame, Series, or scalar to `result`, "
                "and optionally choose a Plotly chart.\n"
                f"Schema: {schema_summary}\n"
                f"Question: {query}"
            )
            structured = llm.with_structured_output(_EDACopilotPlan)
            parsed = structured.invoke(prompt)
            plan = parsed if isinstance(parsed, _EDACopilotPlan) else _EDACopilotPlan.model_validate(parsed)
            return plan, None
        except Exception as exc:
            return None, f"LLM fallback ({type(exc).__name__})"

    def _rule_based_answer(self, query: str) -> dict[str, Any]:
        q = query.strip().lower()
        df = self.df
        num_cols = [c for c in df.select_dtypes(include=[np.number]).columns if c != self.target_col]
        mentioned = _match_columns_in_query(query, df)

        # 1. Missing values / nulls
        if any(k in q for k in ("missing", "null", "nan", "empty")):
            miss = df.isna().sum()
            tbl = pd.DataFrame({
                "Column": miss.index.astype(str),
                "Missing Count": miss.values.astype(int),
                "Missing %": np.round((miss.values / max(len(df), 1)) * 100.0, 2),
                "Dtype": [str(df[c].dtype) for c in df.columns],
            }).sort_values("Missing Count", ascending=False)
            total_miss = int(miss.sum())
            code = (
                "miss = df.isna().sum()\n"
                "result = pd.DataFrame({'Column': miss.index, 'Missing Count': miss.values, "
                "'Missing %': (miss.values / len(df) * 100).round(2)}).sort_values('Missing Count', ascending=False)"
            )
            fig = None
            non_zero = tbl[tbl["Missing Count"] > 0]
            if not non_zero.empty:
                fig = px.bar(non_zero, x="Column", y="Missing Count", title="Missing Values by Column")
                fig.update_layout(height=320, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
            return {
                "answer": f"Found **{total_miss:,}** total missing cell(s) across {int((miss > 0).sum())} column(s).",
                "table": tbl,
                "figure": fig,
                "code": code,
                "engine": "Deterministic PandasAI Engine",
            }

        # 2. Outliers / anomalies / spikes
        if any(k in q for k in ("outlier", "anomal", "extreme", "spike", "iqr")):
            out_rep = detect_outliers(df, numeric_cols=num_cols or None)
            counts = out_rep.get("outlier_counts", {})
            tbl = pd.DataFrame(
                [{"Column": k, "Outlier Count": v, "Outlier %": round(v / max(len(df), 1) * 100, 2)} for k, v in counts.items()]
            ).sort_values("Outlier Count", ascending=False) if counts else pd.DataFrame()
            top_col = tbl.iloc[0]["Column"] if not tbl.empty else (num_cols[0] if num_cols else None)
            fig = _build_plotly_chart(df, "box", None, top_col, self.target_col, f"Outlier Box Plot: {top_col}") if top_col else None
            code = (
                "Q1 = df.select_dtypes('number').quantile(0.25)\n"
                "Q3 = df.select_dtypes('number').quantile(0.75)\n"
                "IQR = Q3 - Q1\n"
                "result = ((df.select_dtypes('number') < (Q1 - 1.5 * IQR)) | "
                "(df.select_dtypes('number') > (Q3 + 1.5 * IQR))).sum().sort_values(ascending=False)"
            )
            return {
                "answer": f"Detected **{int(out_rep.get('summary', 0)):,}** IQR outliers across numeric columns (top: `{top_col}`).",
                "table": tbl,
                "figure": fig,
                "code": code,
                "engine": "Deterministic PandasAI Engine",
            }

        # 3. Correlations
        if any(k in q for k in ("correlat", "relation", "impact", "depend", "heatmap")):
            corr_rep = compute_correlations(df, target_col=self.target_col)
            top_corr = corr_rep.get("top_correlated") or []
            if top_corr:
                tbl = pd.DataFrame(top_corr, columns=["Feature", f"Correlation with {self.target_col}"])
                fig = px.bar(
                    tbl.head(10),
                    x=f"Correlation with {self.target_col}",
                    y="Feature",
                    orientation="h",
                    title=f"Top Correlations with {self.target_col}",
                )
                fig.update_layout(height=340, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
                top_f, top_v = top_corr[0]
                ans = f"Strongest correlation with `{self.target_col}` is **`{top_f}`** (`r = {top_v:+.4f}`)."
            else:
                gen = corr_rep.get("top_correlated_general") or []
                tbl = pd.DataFrame(gen, columns=["Feature A", "Feature B", "Correlation"])
                fig = None
                ans = f"Computed pairwise numeric correlations across {len(num_cols)} numeric features."
            code = (
                f"result = df.select_dtypes('number').corr()['{self.target_col}'].drop('{self.target_col}').sort_values(key=abs, ascending=False)"
                if self.target_col
                else "result = df.select_dtypes('number').corr()"
            )
            return {
                "answer": ans,
                "table": tbl,
                "figure": fig,
                "code": code,
                "engine": "Deterministic PandasAI Engine",
            }

        # 4. Duplicates / Unique cardinality
        if any(k in q for k in ("duplicate", "unique", "distinct", "cardinality")):
            dup_cnt = int(df.duplicated().sum())
            tbl = pd.DataFrame({
                "Column": df.columns.astype(str),
                "Unique Values": [int(df[c].nunique(dropna=True)) for c in df.columns],
                "Data Type": [str(df[c].dtype) for c in df.columns],
            }).sort_values("Unique Values", ascending=False)
            code = "result = df.nunique().reset_index(name='Unique Values')"
            return {
                "answer": f"Found **{dup_cnt:,}** exact duplicate row(s) out of {len(df):,} total rows.",
                "table": tbl,
                "figure": None,
                "code": code,
                "engine": "Deterministic PandasAI Engine",
            }

        # 5. Plot / Distribution / Top-K on mentioned columns
        if len(mentioned) >= 2 and all(pd.api.types.is_numeric_dtype(df[c]) for c in mentioned[:2]):
            c1, c2 = mentioned[0], mentioned[1]
            fig = _build_plotly_chart(df, "scatter", c1, c2, self.target_col, f"{c1} vs {c2}")
            corr_val = float(df[c1].corr(df[c2]))
            tbl = df[[c1, c2] + ([self.target_col] if self.target_col else [])].head(15)
            code = f"result = df[['{c1}', '{c2}']].corr()"
            return {
                "answer": f"Plotted **{c1}** vs **{c2}** (Pearson correlation `r = {corr_val:+.4f}`).",
                "table": tbl,
                "figure": fig,
                "code": code,
                "engine": "Deterministic PandasAI Engine",
            }

        if len(mentioned) >= 1:
            col = mentioned[0]
            if pd.api.types.is_numeric_dtype(df[col]):
                fig = _build_plotly_chart(df, "histogram", col, None, self.target_col, f"Distribution of {col}")
                if any(k in q for k in ("top", "highest", "max", "largest")):
                    tbl = df.sort_values(col, ascending=False).head(10)
                    code = f"result = df.sort_values('{col}', ascending=False).head(10)"
                    ans = f"Top 10 highest rows by **`{col}`** (max = `{df[col].max():.4g}`, mean = `{df[col].mean():.4g}`)."
                elif any(k in q for k in ("low", "min", "smallest")):
                    tbl = df.sort_values(col, ascending=True).head(10)
                    code = f"result = df.sort_values('{col}', ascending=True).head(10)"
                    ans = f"Lowest 10 rows by **`{col}`** (min = `{df[col].min():.4g}`, mean = `{df[col].mean():.4g}`)."
                else:
                    tbl = df[col].describe().to_frame(name=col).reset_index()
                    code = f"result = df['{col}'].describe()"
                    ans = f"Summary & distribution for **`{col}`** (mean = `{df[col].mean():.4g}`, std = `{df[col].std():.4g}`)."
                return {"answer": ans, "table": tbl, "figure": fig, "code": code, "engine": "Deterministic PandasAI Engine"}

            # Categorical column mentioned
            vc = df[col].astype(str).value_counts().head(15).reset_index()
            vc.columns = [col, "Count"]
            fig = _build_plotly_chart(df, "bar", col, None, None, f"Top Categories in {col}")
            return {
                "answer": f"Value counts for categorical column **`{col}`** ({df[col].nunique()} unique values).",
                "table": vc,
                "figure": fig,
                "code": f"result = df['{col}'].value_counts().head(15)",
                "engine": "Deterministic PandasAI Engine",
            }

        # 6. Default: Comprehensive Dataset Summary + Top Signal Chart
        desc = df.describe(include="all").T.reset_index().rename(columns={"index": "Column"})
        focus_col = num_cols[0] if num_cols else (str(df.columns[0]) if len(df.columns) else None)
        fig = (
            _build_plotly_chart(df, "histogram", focus_col, None, self.target_col, f"Distribution of {focus_col}")
            if focus_col and pd.api.types.is_numeric_dtype(df[focus_col])
            else None
        )
        return {
            "answer": (
                f"Dataset has **{len(df):,} rows** and **{df.shape[1]} columns** "
                f"({len(num_cols)} numeric features, target=`{self.target_col or 'Unlabeled'}`)."
            ),
            "table": desc,
            "figure": fig,
            "code": "result = df.describe(include='all').T.reset_index()",
            "engine": "Deterministic PandasAI Engine",
        }

    def chat(self, query: str) -> dict[str, Any]:
        """Answer a natural-language EDA question with insight text, DataFrame, chart, and code."""
        if not query or not query.strip():
            return self._rule_based_answer("summarize dataset")

        plan, llm_note = self._try_llm_plan(query)
        if plan is not None:
            try:
                exec_res = _safe_exec_pandas(plan.pandas_code, self.df)
                table = exec_res if isinstance(exec_res, pd.DataFrame) else None
                scalar_note = f" Result: `{exec_res}`" if (table is None and exec_res is not None) else ""
                fig = _build_plotly_chart(
                    self.df,
                    plan.chart_type,
                    plan.x_col,
                    plan.y_col,
                    plan.color_col or self.target_col,
                    plan.chart_title or query,
                )
                return {
                    "answer": f"{plan.answer_summary}{scalar_note}",
                    "table": table,
                    "figure": fig,
                    "code": plan.pandas_code,
                    "engine": f"PandasAI-LLM ({self.agent_mode})",
                }
            except Exception as exc:
                llm_note = f"Code sandbox fallback ({type(exc).__name__})"

        res = self._rule_based_answer(query)
        if llm_note:
            res["answer"] = f"{res['answer']} _({llm_note})_"
        return res


def ask_eda_copilot(
    df: pd.DataFrame,
    query: str,
    target_col: Optional[str] = None,
    agent_mode: Literal["rule_based", "ollama", "gemini"] = "rule_based",
    llm_model: Optional[str] = None,
    api_key: Optional[str] = None,
) -> dict[str, Any]:
    """Convenience function wrapping SmartEDACopilot(df).chat(query)."""
    copilot = SmartEDACopilot(
        df=df,
        target_col=target_col,
        agent_mode=agent_mode,
        llm_model=llm_model,
        api_key=api_key,
    )
    return copilot.chat(query)
