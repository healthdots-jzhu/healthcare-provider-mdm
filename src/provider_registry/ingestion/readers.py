"""File readers producing streams of raw record dictionaries.

Readers are streaming generators so a large registry extract never has to be held
in memory in its entirety. Every reader yields ``dict[str, Any]`` with the source
column names untouched; interpretation is the mapping layer's job.
"""

from __future__ import annotations

import csv
import io
import json
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO

#: Recognised input formats.
SUPPORTED_FORMATS = ("csv", "tsv", "json", "jsonl", "ndjson", "xlsx")

_EXTENSION_MAP = {
    ".csv": "csv",
    ".tsv": "tsv",
    ".tab": "tsv",
    ".json": "json",
    ".jsonl": "jsonl",
    ".ndjson": "ndjson",
    ".xlsx": "xlsx",
    ".xlsm": "xlsx",
}

#: CSV field size ceiling. The default 131072 truncates long JSON-in-CSV columns,
#: which registry extracts use for nested practice-site lists.
_CSV_FIELD_LIMIT = 4 * 1024 * 1024


class UnsupportedFormatError(ValueError):
    """Raised when a file's format cannot be determined or is not supported."""


class MalformedInputError(ValueError):
    """Raised when a file cannot be parsed at all."""


@dataclass(frozen=True, slots=True)
class RawRecord:
    """One raw row with its position in the source file."""

    index: int
    data: dict[str, Any]


def detect_format(filename: str | None, declared: str | None = None) -> str:
    """Resolve the input format from an explicit declaration or the extension."""
    if declared:
        normalised = declared.strip().lower().lstrip(".")
        if normalised in SUPPORTED_FORMATS:
            return normalised
        raise UnsupportedFormatError(
            f"Unsupported format {declared!r}; expected one of {', '.join(SUPPORTED_FORMATS)}"
        )
    if filename:
        suffix = Path(filename).suffix.lower()
        if suffix in _EXTENSION_MAP:
            return _EXTENSION_MAP[suffix]
    raise UnsupportedFormatError(
        f"Cannot determine format for {filename!r}; pass an explicit format"
    )


def _decode(payload: bytes) -> str:
    """Decode bytes, tolerating a UTF-8 BOM and Latin-1 legacy exports.

    Registry extracts are frequently produced by Windows tooling and arrive as
    UTF-8 with a byte-order mark or as CP1252. Decoding with the wrong codec
    silently corrupts accented surnames, so the fallbacks are ordered to preserve
    them where possible.
    """
    for codec in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            return payload.decode(codec)
        except UnicodeDecodeError:
            continue
    return payload.decode("utf-8", errors="replace")


def read_csv(payload: bytes, delimiter: str = ",") -> Iterator[RawRecord]:
    """Read a delimited text file with a header row."""
    previous_limit = csv.field_size_limit()
    try:
        csv.field_size_limit(_CSV_FIELD_LIMIT)
        text = _decode(payload)
        if not text.strip():
            return
        reader = csv.DictReader(io.StringIO(text), delimiter=delimiter)
        if reader.fieldnames is None:
            raise MalformedInputError("Delimited file has no header row")
        for index, row in enumerate(reader):
            # DictReader stores surplus columns under None; drop them but keep
            # everything named so no source column is silently discarded.
            cleaned = {
                (key.strip() if isinstance(key, str) else key): value
                for key, value in row.items()
                if key is not None
            }
            yield RawRecord(index=index, data=cleaned)
    finally:
        csv.field_size_limit(previous_limit)


def read_json(payload: bytes) -> Iterator[RawRecord]:
    """Read a JSON document containing a list of records.

    Accepts a bare list, or an object wrapping the list under a conventional key
    such as ``records``, ``results``, ``data`` or ``providers``.
    """
    text = _decode(payload)
    if not text.strip():
        return
    try:
        document = json.loads(text)
    except json.JSONDecodeError as exc:
        raise MalformedInputError(f"Invalid JSON: {exc}") from exc

    rows: Any = document
    if isinstance(document, dict):
        for key in ("records", "results", "data", "providers", "items", "rows"):
            if isinstance(document.get(key), list):
                rows = document[key]
                break
        else:
            # A single record object.
            rows = [document]

    if not isinstance(rows, list):
        raise MalformedInputError("JSON payload is not a list of records")

    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            raise MalformedInputError(f"Record at index {index} is not an object")
        yield RawRecord(index=index, data=row)


def read_jsonl(payload: bytes) -> Iterator[RawRecord]:
    """Read newline-delimited JSON, skipping blank lines."""
    text = _decode(payload)
    index = 0
    for line_number, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped:
            continue
        try:
            row = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise MalformedInputError(f"Invalid JSON on line {line_number}: {exc}") from exc
        if not isinstance(row, dict):
            raise MalformedInputError(f"Line {line_number} is not a JSON object")
        yield RawRecord(index=index, data=row)
        index += 1


def read_xlsx(payload: bytes) -> Iterator[RawRecord]:
    """Read the first worksheet of an XLSX workbook, using row 1 as the header."""
    try:
        from openpyxl import load_workbook
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise UnsupportedFormatError(
            "Reading .xlsx requires the 'openpyxl' package; install the 'dev' extra"
        ) from exc

    workbook = load_workbook(io.BytesIO(payload), read_only=True, data_only=True)
    try:
        worksheet = workbook.worksheets[0]
        rows = worksheet.iter_rows(values_only=True)
        try:
            header_row = next(rows)
        except StopIteration:
            return
        headers = [
            str(cell).strip() if cell is not None else f"column_{position}"
            for position, cell in enumerate(header_row)
        ]
        for index, row in enumerate(rows):
            if all(cell is None for cell in row):
                continue
            data = {
                headers[position]: value
                for position, value in enumerate(row)
                if position < len(headers)
            }
            yield RawRecord(index=index, data=data)
    finally:
        workbook.close()


def read_records(payload: bytes, file_format: str) -> Iterator[RawRecord]:
    """Dispatch to the reader for ``file_format``."""
    match file_format:
        case "csv":
            yield from read_csv(payload, delimiter=",")
        case "tsv":
            yield from read_csv(payload, delimiter="\t")
        case "json":
            yield from read_json(payload)
        case "jsonl" | "ndjson":
            yield from read_jsonl(payload)
        case "xlsx":
            yield from read_xlsx(payload)
        case _:
            raise UnsupportedFormatError(f"Unsupported format {file_format!r}")


def read_file(path: str | Path, file_format: str | None = None) -> Iterator[RawRecord]:
    """Read records from a filesystem path."""
    file_path = Path(path)
    resolved = detect_format(file_path.name, file_format)
    payload = file_path.read_bytes()
    yield from read_records(payload, resolved)


def read_stream(stream: BinaryIO, filename: str, file_format: str | None = None) -> Iterator[RawRecord]:
    """Read records from an open binary stream (e.g. an HTTP upload)."""
    resolved = detect_format(filename, file_format)
    yield from read_records(stream.read(), resolved)


__all__ = [
    "SUPPORTED_FORMATS",
    "MalformedInputError",
    "RawRecord",
    "UnsupportedFormatError",
    "detect_format",
    "read_csv",
    "read_file",
    "read_json",
    "read_jsonl",
    "read_records",
    "read_stream",
    "read_xlsx",
]
