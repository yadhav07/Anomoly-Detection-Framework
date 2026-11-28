"""Generate feature-attribution explanations for anomaly-detection results."""

from __future__ import annotations

from typing import Any, Iterable, Mapping, Sequence


class SHAPExplainer:
    """Explain predictions with SHAP when available, otherwise use a safe fallback."""

    def __init__(self, feature_names: Sequence[str] | None = None) -> None:
        self.feature_names = list(feature_names or [])

    def explain(
        self,
        model: Any,
        data: Any,
        feature_names: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        names = list(feature_names or self.feature_names)
        if names:
            self.feature_names = names

        try:
            import shap  # type: ignore[import-not-found]

            explainer = shap.Explainer(model)
            values = explainer(data)
            return self._format_shap_values(values, names)
        except (ImportError, AttributeError, TypeError, ValueError):
            return self._format_feature_fallback(data, names)

    def _format_shap_values(self, values: Any, names: Sequence[str]) -> dict[str, Any]:
        try:
            raw = values.values
        except AttributeError:
            raw = values

        try:
            import numpy as np

            array = np.asarray(raw)
            if array.ndim == 3:
                array = np.mean(np.abs(array), axis=2)
            elif array.ndim == 1:
                array = array.reshape(-1, 1)

            if not names:
                names = [f"feature_{i}" for i in range(array.shape[1])]
            mean_importance = np.mean(np.abs(array), axis=0)
            contribution_rows = []
            for row_index, row in enumerate(array[:20]):
                contributions = [
                    {"feature": name, "value": float(row[index])}
                    for index, name in enumerate(names)
                    if index < len(row)
                ]
                contribution_rows.append(
                    {"row": row_index, "contributions": contributions}
                )
            return {
                "method": "shap",
                "feature_names": list(names),
                "feature_importance": [
                    {"feature": name, "importance": float(mean_importance[index])}
                    for index, name in enumerate(names)
                    if index < len(mean_importance)
                ],
                "row_contributions": contribution_rows,
            }
        except (ImportError, TypeError, ValueError):
            return self._format_feature_fallback(values, names)

    def _format_feature_fallback(
        self, data: Any, names: Sequence[str]
    ) -> dict[str, Any]:
        if not names:
            names = self._infer_feature_names(data)

        importance = []
        for index, name in enumerate(names):
            column = self._column_values(data, index, name)
            if not column:
                importance.append({"feature": name, "importance": 0.0})
                continue
            mean = sum(column) / len(column)
            variance = sum((value - mean) ** 2 for value in column) / len(column)
            importance.append({"feature": name, "importance": float(variance**0.5)})

        return {
            "method": "variance_fallback",
            "feature_names": list(names),
            "feature_importance": importance,
            "row_contributions": [],
        }

    def _infer_feature_names(self, data: Any) -> list[str]:
        try:
            columns = list(data.columns)
            if columns:
                return [str(column) for column in columns]
        except AttributeError:
            pass
        try:
            width = len(data[0])
            return [f"feature_{index}" for index in range(width)]
        except (TypeError, IndexError, KeyError):
            return []

    def _column_values(
        self, data: Any, index: int, name: str
    ) -> list[float]:
        try:
            if name in data.columns:
                values = data[name].tolist()
                return self._numeric_values(values)
        except (AttributeError, KeyError, TypeError):
            pass

        try:
            return self._numeric_values([row[index] for row in data])
        except (TypeError, IndexError, KeyError):
            return []

    @staticmethod
    def _numeric_values(values: Iterable[Any]) -> list[float]:
        result = []
        for value in values:
            try:
                result.append(float(value))
            except (TypeError, ValueError):
                continue
        return result
