"""Layer 5: Local Security Implementation.

Provides:
1. Data Masking: Masks personal information (names, emails, phones, SSNs) in text,
   dictionaries, and DataFrames before entering log files or metadata outputs.
2. Local File Permissions: Applies OS-level read-only permissions to lock
   checkpoints, baselines, and model files safely.
3. Data Integrity (Hashing): Uses hashlib MD5 to hash uploaded datasets and
   verify that source data remains untampered.
"""

from __future__ import annotations

import hashlib
import os
import re
import stat
from pathlib import Path
from typing import Any, Iterable

import pandas as pd

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_PHONE_RE = re.compile(
    r"(?<!\w)(?:\+?\d{1,3}[\s.-]?)?(?:\(?\d{3}\)?[\s.-]?)\d{3}[\s.-]?\d{4}(?!\w)"
)
_SSN_RE = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")

DEFAULT_PII_COLUMN_KEYWORDS = (
    "name",
    "first_name",
    "last_name",
    "full_name",
    "email",
    "e-mail",
    "mail",
    "phone",
    "mobile",
    "tel",
    "ssn",
    "social_security",
    "passport",
    "address",
)


class DataIntegrityError(RuntimeError):
    """Raised when dataset MD5 integrity verification fails."""


def mask_pii_text(text: str) -> str:
    """Mask common PII patterns (emails, SSNs, phone numbers) inside free text."""
    if not isinstance(text, str) or not text:
        return text
    masked = _EMAIL_RE.sub("[MASKED_EMAIL]", text)
    masked = _SSN_RE.sub("[MASKED_SSN]", masked)
    masked = _PHONE_RE.sub("[MASKED_PHONE]", masked)
    return masked


def mask_pii_value(value: Any, key_hint: str | None = None) -> Any:
    """Recursively mask PII in strings, dicts, lists, and tuples."""
    if key_hint:
        lowered = key_hint.lower()
        if any(token in lowered for token in DEFAULT_PII_COLUMN_KEYWORDS):
            if isinstance(value, (str, int, float)) and value is not None:
                return "[MASKED_PII]"
    if isinstance(value, str):
        return mask_pii_text(value)
    if isinstance(value, dict):
        return {k: mask_pii_value(v, key_hint=str(k)) for k, v in value.items()}
    if isinstance(value, list):
        return [mask_pii_value(item) for item in value]
    if isinstance(value, tuple):
        return tuple(mask_pii_value(item) for item in value)
    return value


def detect_pii_columns(df: pd.DataFrame) -> list[str]:
    """Heuristically identify DataFrame columns likely containing PII."""
    pii_cols: list[str] = []
    for col in df.columns:
        col_lower = str(col).lower()
        if any(keyword in col_lower for keyword in DEFAULT_PII_COLUMN_KEYWORDS):
            pii_cols.append(col)
            continue
        if pd.api.types.is_object_dtype(df[col]) or pd.api.types.is_string_dtype(df[col]):
            sample = df[col].dropna().astype(str).head(25)
            if sample.apply(
                lambda s: bool(_EMAIL_RE.search(s) or _SSN_RE.search(s))
            ).any():
                pii_cols.append(col)
    return pii_cols


def mask_dataframe_pii(
    df: pd.DataFrame,
    pii_columns: Iterable[str] | None = None,
    auto_detect: bool = True,
    inplace: bool = False,
) -> tuple[pd.DataFrame, list[str]]:
    """Mask PII columns in a DataFrame before logging or exporting previews.

    Returns:
        Tuple of (masked_dataframe, list_of_masked_columns).
    """
    target_df = df if inplace else df.copy()
    cols_to_mask: set[str] = set(pii_columns or [])
    if auto_detect:
        cols_to_mask.update(detect_pii_columns(target_df))

    masked_cols = [c for c in target_df.columns if c in cols_to_mask]
    for col in masked_cols:
        col_lower = str(col).lower()
        if "email" in col_lower or "mail" in col_lower:
            token = "[MASKED_EMAIL]"
        elif "name" in col_lower:
            token = "[MASKED_NAME]"
        elif "phone" in col_lower or "mobile" in col_lower or "tel" in col_lower:
            token = "[MASKED_PHONE]"
        else:
            token = "[MASKED_PII]"
        target_df[col] = target_df[col].apply(
            lambda v: token if pd.notna(v) else v
        )
    return target_df, masked_cols


def lock_file_readonly(path: str | os.PathLike[str]) -> Path:
    """Apply OS-level read-only permissions to a file to prevent tampering."""
    target = Path(path)
    if not target.exists():
        raise FileNotFoundError(f"Cannot lock non-existent path: {target}")
    if os.name == "nt":
        os.chmod(target, stat.S_IREAD)
    else:
        os.chmod(target, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
    return target


def unlock_file_writable(path: str | os.PathLike[str]) -> Path:
    """Restore owner write permissions on a locked file when authorized."""
    target = Path(path)
    if not target.exists():
        raise FileNotFoundError(f"Cannot unlock non-existent path: {target}")
    try:
        if os.name == "nt":
            os.chmod(target, stat.S_IWRITE | stat.S_IREAD)
            # On Windows, also try to remove read-only attribute
            import ctypes
            ctypes.windll.kernel32.SetFileAttributesW(str(target), 128)  # FILE_ATTRIBUTE_NORMAL
        else:
            os.chmod(target, stat.S_IWUSR | stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
    except Exception:
        pass
    return target


def is_readonly(path: str | os.PathLike[str]) -> bool:
    """Return True if the file is currently marked read-only at the OS level."""
    target = Path(path)
    if not target.exists():
        raise FileNotFoundError(f"Path does not exist: {target}")
    mode = target.stat().st_mode
    return not bool(mode & stat.S_IWRITE)


def compute_md5_file(path: str | os.PathLike[str], chunk_size: int = 8192) -> str:
    """Compute the MD5 hex digest of a file on disk."""
    target = Path(path)
    if not target.is_file():
        raise FileNotFoundError(f"Dataset file not found: {target}")
    digest = hashlib.md5()
    with target.open("rb") as fh:
        for chunk in iter(lambda: fh.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def compute_md5_dataframe(df: pd.DataFrame) -> str:
    """Compute a deterministic MD5 hex digest for a pandas DataFrame."""
    digest = hashlib.md5()
    schema_sig = "|".join(f"{col}:{dtype}" for col, dtype in zip(df.columns, df.dtypes))
    digest.update(schema_sig.encode("utf-8"))
    row_hashes = pd.util.hash_pandas_object(df, index=True).to_numpy()
    digest.update(row_hashes.tobytes())
    return digest.hexdigest()


def verify_file_integrity(
    path: str | os.PathLike[str],
    expected_md5: str,
    raise_on_mismatch: bool = True,
) -> bool:
    """Verify a dataset file matches its expected MD5 digest."""
    actual = compute_md5_file(path)
    matches = actual.lower() == expected_md5.lower()
    if not matches and raise_on_mismatch:
        raise DataIntegrityError(
            f"Integrity check failed for {path}: expected {expected_md5}, got {actual}"
        )
    return matches


def verify_dataframe_integrity(
    df: pd.DataFrame,
    expected_md5: str,
    raise_on_mismatch: bool = True,
) -> bool:
    """Verify a DataFrame matches its expected MD5 digest."""
    actual = compute_md5_dataframe(df)
    matches = actual.lower() == expected_md5.lower()
    if not matches and raise_on_mismatch:
        raise DataIntegrityError(
            f"DataFrame integrity check failed: expected {expected_md5}, got {actual}"
        )
    return matches
