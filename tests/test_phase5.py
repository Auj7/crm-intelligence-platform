"""
Phase 5 Verification Tests — Pipeline + Batch Processor + File I/O.

Tests:
- File I/O (read, inspect, validate, write)
- Pipeline structure (without LLM)
- Batch processor structure
- Checkpoint manager
- CLI script imports

Note: Live pipeline tests require Ollama + models running.
Those should be tested manually:
    python scripts/run_classification.py data/inputs/sample.csv --yes

Usage:
    python -m tests.test_phase5
"""

import sys
import tempfile
from pathlib import Path

import polars as pl


# ============================================================
# File I/O tests
# ============================================================

def test_file_inspect():
    """Inspect CSV and Excel files."""
    print("Testing file inspection...")

    from backend.data.file_io import inspect_file

    with tempfile.NamedTemporaryFile(suffix=".csv", delete=False, mode="w", encoding="utf-8") as f:
        f.write("Case ID,info,Resolution\n")
        f.write("1,Customer login issue,Reset password\n")
        f.write("2,Payment issue,Refunded\n")
        csv_path = Path(f.name)

    try:
        info = inspect_file(csv_path)
        assert info.format == "csv"
        assert info.row_count == 2
        assert "info" in info.column_names
        assert "Resolution" in info.column_names
        print(f"  ✓ CSV: {info.row_count} rows, {len(info.column_names)} cols, {info.file_size_mb}MB")
    finally:
        csv_path.unlink(missing_ok=True)


def test_file_validation():
    """Validate required columns exist."""
    print("Testing column validation...")

    from backend.data.file_io import validate_input_columns

    # Good file
    df = pl.DataFrame({"Case ID": [1, 2], "info": ["a", "b"], "Resolution": ["c", "d"]})
    v = validate_input_columns(df)
    assert v["valid"]
    assert v["resolved_info_field"] == "info"
    assert v["resolved_resolution_field"] == "Resolution"
    print("  ✓ Valid file: detected required columns")

    # Case-insensitive matching
    df2 = pl.DataFrame({"Case ID": [1], "INFO": ["a"], "RESOLUTION": ["b"]})
    v2 = validate_input_columns(df2)
    assert v2["valid"]
    assert v2["resolved_info_field"] == "INFO"
    assert len(v2["warnings"]) >= 1  # Should warn about case-insensitive
    print("  ✓ Case-insensitive matching with warning")

    # Missing required
    df3 = pl.DataFrame({"Case ID": [1], "OtherCol": ["x"]})
    v3 = validate_input_columns(df3)
    assert not v3["valid"]
    assert "info" in v3["missing_required"]
    print("  ✓ Missing required → invalid + listed")

    # Resolution missing (warning, not error)
    df4 = pl.DataFrame({"info": ["a"]})
    v4 = validate_input_columns(df4)
    assert v4["valid"]  # info exists
    assert not v4["resolved_resolution_field"]
    assert any("Closure will be 'No'" in w for w in v4["warnings"])
    print("  ✓ Missing Resolution → warning (not error)")


def test_extract_text_helpers():
    """Helpers for pulling text from rows."""
    print("Testing text extraction helpers...")

    from backend.data.file_io import extract_case_text, extract_resolution_text

    row = {"info": "Customer issue", "Resolution": "Fixed it", "OtherCol": 42}

    assert extract_case_text(row, "info") == "Customer issue"
    assert extract_resolution_text(row, "Resolution") == "Fixed it"

    # None handling
    row_with_none = {"info": None, "Resolution": "fix"}
    assert extract_case_text(row_with_none, "info") == ""

    # Missing column
    assert extract_resolution_text(row, None) == ""

    print("  ✓ Text extraction handles None/missing gracefully")


def test_output_path_generation():
    """Generate output paths with timestamps."""
    print("Testing output path generation...")

    from backend.data.file_io import generate_output_path

    input_path = Path("data/inputs/cases_2026.xlsx")
    output = generate_output_path(input_path, suffix="enriched")

    assert output.name.startswith("cases_2026_enriched_")
    assert output.suffix == ".xlsx"
    assert "20" in output.name  # Year prefix

    print(f"  ✓ Generated: {output.name}")


# ============================================================
# Pipeline structure (no LLM)
# ============================================================

def test_pipeline_imports():
    """Pipeline imports work."""
    print("Testing pipeline imports...")

    from backend.core.pipeline import (  # noqa
        ClassificationPipeline,
        ProcessedCase,
        get_pipeline,
    )

    # Just verify ProcessedCase model
    case = ProcessedCase(
        sector="Test", category="Test", sub_category="Test",
        root_cause="Test", confidence="90%", closure="Yes",
        processing_tier="cache",
    )
    assert case.sector == "Test"
    print("  ✓ Pipeline imports + ProcessedCase model work")


# ============================================================
# Batch processor structure
# ============================================================

def test_batch_stats():
    """BatchStats model."""
    print("Testing BatchStats...")

    from backend.core.batch_processor import BatchStats
    import time

    s = BatchStats(total_rows=1000, start_time=time.time() - 10)
    s.processed = 500
    s.tier_counts["cache"] = 200
    s.tier_counts["llm_required"] = 300
    s.confidence_tiers["High"] = 400
    s.confidence_tiers["Low"] = 100
    s.needs_review_count = 50

    assert s.elapsed_seconds > 0
    assert s.throughput_per_sec > 0

    summary = s.summary()
    assert "Processed:" in summary
    assert "cache" in summary
    assert "Needs review" in summary
    print(f"  ✓ BatchStats summary works")


def test_checkpoint_manager():
    """Checkpoint save/load/clear."""
    print("Testing CheckpointManager...")

    from backend.core.batch_processor import CheckpointManager

    with tempfile.TemporaryDirectory() as tmpdir:
        ckpt = CheckpointManager(Path(tmpdir) / "test_ckpt.json")

        # Empty load
        last_idx, partial = ckpt.load()
        assert last_idx == 0
        assert partial == []

        # Save + load
        results = [{"row": 1, "sector": "A"}, {"row": 2, "sector": "B"}]
        ckpt.save(2, results)

        last_idx2, partial2 = ckpt.load()
        assert last_idx2 == 2
        assert len(partial2) == 2
        assert partial2[0]["sector"] == "A"

        # Clear
        ckpt.clear()
        last_idx3, _ = ckpt.load()
        assert last_idx3 == 0

        print("  ✓ Save → Load → Clear cycle works")


# ============================================================
# Imports
# ============================================================

def test_phase5_imports():
    """All Phase 5 components importable (direct submodule imports)."""
    print("Testing Phase 5 imports...")

    from backend.core.batch_processor import (  # noqa
        BatchProcessor,
        BatchStats,
        CheckpointManager,
        process_file,
    )
    from backend.core.pipeline import (  # noqa
        ClassificationPipeline,
        ProcessedCase,
    )
    from backend.data.file_io import (  # noqa
        detect_format,
        extract_case_text,
        generate_output_path,
        inspect_file,
        read_file,
        validate_input_columns,
        write_output_file,
    )
    print("  ✓ All Phase 5 imports OK")


# ============================================================
# CLI script
# ============================================================

def test_cli_script_exists():
    """Verify CLI script is present and parseable."""
    print("Testing CLI script presence...")

    from backend.core.config import _project_root
    script = _project_root() / "scripts" / "run_classification.py"
    assert script.exists(), f"CLI script missing: {script}"

    # Verify it's syntactically valid Python
    content = script.read_text(encoding="utf-8")
    compile(content, str(script), "exec")
    print(f"  ✓ Script present + valid: {script.name}")


# ============================================================
# Runner
# ============================================================

def run_all():
    tests = [
        ("Imports", test_phase5_imports),
        ("File: inspect", test_file_inspect),
        ("File: validation", test_file_validation),
        ("File: text extraction", test_extract_text_helpers),
        ("File: output path gen", test_output_path_generation),
        ("Pipeline: imports + models", test_pipeline_imports),
        ("Batch: stats model", test_batch_stats),
        ("Batch: checkpoint manager", test_checkpoint_manager),
        ("CLI script presence", test_cli_script_exists),
    ]

    print("\n" + "=" * 70)
    print("  Phase 5 Verification — Pipeline + Batch + File I/O")
    print("=" * 70)

    passed = failed = 0
    for name, fn in tests:
        print(f"\n[{name}]")
        try:
            fn()
            passed += 1
        except Exception as e:
            failed += 1
            print(f"  ✗ FAILED: {type(e).__name__}: {e}")
            import traceback
            traceback.print_exc()

    print("\n" + "=" * 70)
    print(f"  Results: {passed} passed, {failed} failed")
    print("=" * 70)

    if failed == 0:
        print("\n🎉 Phase 5 ready! Proceed to Phase 6 (UI + Docs).")
        print("\nLive pipeline test (requires Ollama + models):")
        print("  python scripts/run_classification.py data/inputs/sample.csv --yes")
    return failed == 0


if __name__ == "__main__":
    sys.exit(0 if run_all() else 1)
