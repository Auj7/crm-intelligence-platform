"""
File I/O — Read CRM input files (Excel/CSV) and write enriched outputs.

Uses Polars for speed (10x faster than pandas for large files).

Design:
- Preserve ALL original columns (just append 6 new ones)
- Auto-detect format from extension
- Excel in → Excel out, CSV in → CSV out (consistent format)
- Bilingual column name matching (case-insensitive fallback)
"""

from datetime import datetime
from pathlib import Path

import polars as pl
from pydantic import BaseModel

from backend.core.config import get_absolute_path, get_settings
from backend.utils.logger import get_logger

log = get_logger(__name__)


# ============================================================
# Format detection
# ============================================================

def detect_format(file_path: Path) -> str:
    """Return 'csv' | 'xlsx' | 'parquet' based on extension."""
    suffix = file_path.suffix.lower()
    if suffix in (".csv", ".tsv"):
        return "csv"
    if suffix in (".xlsx", ".xlsm", ".xls"):
        return "xlsx"
    if suffix == ".parquet":
        return "parquet"
    raise ValueError(f"Unsupported file format: {suffix}")


# ============================================================
# Inspect file metadata (without loading fully)
# ============================================================

class FileInfo(BaseModel):
    path: Path
    format: str
    row_count: int
    column_names: list[str]
    file_size_mb: float

    class Config:
        arbitrary_types_allowed = True


def inspect_file(file_path: Path | str) -> FileInfo:
    """Quick inspection without loading full data."""
    file_path = Path(file_path)
    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    fmt = detect_format(file_path)
    size_mb = file_path.stat().st_size / 1024 / 1024

    if fmt == "csv":
        try:
            df_lazy = pl.scan_csv(file_path)
            row_count = df_lazy.select(pl.len()).collect().item()
            columns = df_lazy.collect_schema().names()
        except Exception:
            with open(file_path, "rb") as f:
                row_count = sum(1 for _ in f) - 1
            import pandas as pd
            columns = list(pd.read_csv(file_path, nrows=0).columns)

    elif fmt == "xlsx":
        from openpyxl import load_workbook
        wb = load_workbook(file_path, read_only=True, data_only=True)
        ws = wb.active
        columns = [cell.value for cell in next(ws.iter_rows(max_row=1))]
        row_count = (ws.max_row or 1) - 1
        wb.close()
        columns = [c for c in columns if c]

    elif fmt == "parquet":
        df = pl.scan_parquet(file_path)
        row_count = df.select(pl.len()).collect().item()
        columns = df.collect_schema().names()
    else:
        raise ValueError(f"Unsupported: {fmt}")

    return FileInfo(
        path=file_path, format=fmt, row_count=row_count,
        column_names=columns, file_size_mb=round(size_mb, 2),
    )


# ============================================================
# Reading
# ============================================================

def read_file(file_path: Path | str) -> pl.DataFrame:
    """Read into a Polars DataFrame."""
    file_path = Path(file_path)
    fmt = detect_format(file_path)
    log.info(f"Reading {fmt.upper()}: {file_path.name}")

    if fmt == "csv":
        df = pl.read_csv(file_path, infer_schema_length=10000, ignore_errors=False)
    elif fmt == "xlsx":
        df = pl.read_excel(file_path)
    elif fmt == "parquet":
        df = pl.read_parquet(file_path)
    else:
        raise ValueError(f"Unsupported: {fmt}")

    log.info(f"✓ Loaded {len(df):,} rows × {len(df.columns)} columns")
    return df


# ============================================================
# Column resolution (case-insensitive fallback)
# ============================================================

def resolve_column(df: pl.DataFrame, expected_name: str) -> str | None:
    """
    Find a column by name, with case-insensitive fallback.
    Returns the ACTUAL column name in the DataFrame, or None if not found.
    """
    if expected_name in df.columns:
        return expected_name
    for col in df.columns:
        if col.lower() == expected_name.lower():
            return col
    return None


def validate_input_columns(df: pl.DataFrame) -> dict:
    """Validate required input columns exist."""
    settings = get_settings()
    info_col = settings.data.input_fields.info_field
    resolution_col = settings.data.input_fields.resolution_field

    resolved_info = resolve_column(df, info_col)
    resolved_resolution = resolve_column(df, resolution_col)

    warnings = []
    missing = []

    if not resolved_info:
        missing.append(info_col)
    elif resolved_info != info_col:
        warnings.append(f"Info field matched case-insensitively: '{resolved_info}'")

    if not resolved_resolution:
        warnings.append(
            f"Resolution field '{resolution_col}' not found — "
            f"Closure will be 'No' (rule) for all rows"
        )
    elif resolved_resolution != resolution_col:
        warnings.append(f"Resolution field matched case-insensitively: '{resolved_resolution}'")

    return {
        "valid": len(missing) == 0,
        "missing_required": missing,
        "warnings": warnings,
        "found_columns": df.columns,
        "resolved_info_field": resolved_info,
        "resolved_resolution_field": resolved_resolution,
    }


# ============================================================
# Building case text from row
# ============================================================

def extract_case_text(row: dict, info_col: str) -> str:
    """Extract case text from a row dict."""
    value = row.get(info_col)
    return "" if value is None else str(value).strip()


def extract_resolution_text(row: dict, resolution_col: str | None) -> str:
    """Extract resolution text (returns '' if column missing)."""
    if not resolution_col:
        return ""
    value = row.get(resolution_col)
    return "" if value is None else str(value).strip()


# ============================================================
# Writing
# ============================================================

def write_output_file(
    df: pl.DataFrame,
    output_path: Path | str,
    format: str | None = None,
) -> Path:
    """Write enriched DataFrame to disk."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if format is None:
        format = detect_format(output_path)

    log.info(f"Writing {len(df):,} rows to {output_path.name} ({format.upper()})")

    if format == "csv":
        df.write_csv(output_path)
    elif format == "xlsx":
        df.write_excel(output_path, autofit=True)
    elif format == "parquet":
        df.write_parquet(output_path, compression="snappy")
    else:
        raise ValueError(f"Unsupported: {format}")

    log.info(f"✓ Wrote: {output_path}")
    return output_path


def generate_output_path(input_path: Path, suffix: str = "enriched") -> Path:
    """
    Generate output path with timestamp.
    e.g. 'cases.xlsx' → '<outputs>/cases_enriched_20260522_143022.xlsx'
    """
    settings = get_settings()
    outputs_dir = get_absolute_path(settings.paths.outputs_dir)
    outputs_dir.mkdir(parents=True, exist_ok=True)

    stem = input_path.stem
    ext = input_path.suffix
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    return outputs_dir / f"{stem}_{suffix}_{ts}{ext}"


# ============================================================
# Quick test
# ============================================================

if __name__ == "__main__":
    import tempfile

    with tempfile.NamedTemporaryFile(suffix=".csv", delete=False, mode="w", encoding="utf-8") as f:
        f.write("Case ID,info,Resolution\n")
        f.write("1,Customer login failure on app,Reset password and informed user\n")
        f.write("2,Payment was deducted but not credited,Refunded after 24h\n")
        f.write("3,مشكلة في التطبيق,تم الحل\n")
        path = Path(f.name)

    try:
        info = inspect_file(path)
        print(f"File info: {info}")

        df = read_file(path)
        print(f"\nLoaded DataFrame ({len(df)} rows):")
        print(df)

        v = validate_input_columns(df)
        print(f"\nValidation: {v}")
    finally:
        path.unlink(missing_ok=True)

    print("\n✅ File I/O OK")
