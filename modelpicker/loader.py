"""Step 1 of the pipeline: read a CSV file safely.

Real-world CSV files are messy. They can use different encodings, different
separators (comma, semicolon, tab) and can be empty or broken. This module
turns any of those files into a pandas DataFrame, or raises a clear,
friendly error (DataLoadError) that the app can show to the user.
"""

from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

import pandas as pd

# Encodings we try, in order. Plain utf-8 reads almost every modern file. Excel
# adds an invisible "BOM" marker at the start of some files; utf-8 reads those
# too, and pandas removes the marker from the first column name by itself.
# ("utf-8-sig" is a harmless safety net that is rarely reached.) latin-1 never
# fails, so it is the last fallback.
ENCODINGS = ("utf-8", "utf-8-sig", "latin-1")

# Separators we look for in the header line.
DELIMITERS = (",", ";", "\t", "|")

# Extra text values that we treat as "missing". pandas already knows "NA",
# "N/A", "null", "NaN" and an empty cell. We add three more common ones.
EXTRA_MISSING_VALUES = ["?", "-", "--"]

MAX_FILE_MB = 50


class DataLoadError(Exception):
    """Raised when a file cannot be turned into a usable table."""


@dataclass
class LoadedData:
    """The table plus some facts about how we read it."""

    df: pd.DataFrame
    encoding: str
    delimiter: str
    size_kb: float


def _read_bytes(source: str | Path | BinaryIO) -> bytes:
    """Get the raw bytes from a file path or an uploaded file object."""
    if hasattr(source, "read"):  # Streamlit's uploaded file behaves like a file
        raw = source.read()
        if hasattr(source, "seek"):
            source.seek(0)
        return raw
    path = Path(source)
    if not path.exists():
        raise DataLoadError(f"File not found: {path}")
    return path.read_bytes()


def _decode(raw: bytes) -> tuple[str, str]:
    """Turn bytes into text, trying each encoding. Returns (text, encoding)."""
    for enc in ENCODINGS:
        try:
            return raw.decode(enc), enc
        except UnicodeDecodeError:
            continue
    raise DataLoadError("Could not read the file text. Is it really a CSV?")


def detect_delimiter(text: str) -> str:
    """Pick the separator that appears most often in the first line."""
    first_line = text.lstrip("\r\n").split("\n", 1)[0]
    counts = {d: first_line.count(d) for d in DELIMITERS}
    best = max(counts, key=counts.get)
    return best if counts[best] > 0 else ","


def load_csv(source: str | Path | BinaryIO, max_mb: int = MAX_FILE_MB) -> LoadedData:
    """Read a CSV into a DataFrame.

    `source` can be a file path or an uploaded file object.
    Raises DataLoadError with a friendly message if something is wrong.
    """
    raw = _read_bytes(source)

    if len(raw) == 0:
        raise DataLoadError("The file is empty.")
    if len(raw) > max_mb * 1024 * 1024:
        raise DataLoadError(f"The file is larger than {max_mb} MB. Please use a smaller file.")

    text, encoding = _decode(raw)
    delimiter = detect_delimiter(text)

    try:
        df = pd.read_csv(
            io.StringIO(text),
            sep=delimiter,
            na_values=EXTRA_MISSING_VALUES,
        )
    except pd.errors.EmptyDataError:
        raise DataLoadError("The file has no columns.") from None
    except pd.errors.ParserError as err:
        raise DataLoadError(f"The file is not a valid CSV: {err}") from None

    if df.shape[1] == 0:
        raise DataLoadError("The file has no columns.")
    if df.shape[0] == 0:
        raise DataLoadError("The file has column names but no data rows.")

    # Remove accidental spaces around column names: " age " -> "age"
    df.columns = [str(c).strip() for c in df.columns]

    return LoadedData(
        df=df,
        encoding=encoding,
        delimiter=delimiter,
        size_kb=round(len(raw) / 1024, 1),
    )
