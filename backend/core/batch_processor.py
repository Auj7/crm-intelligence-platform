"""
Batch Processor — Processes thousands of cases efficiently with checkpointing.

Features:
- Async parallel batches (configurable concurrency)
- Checkpoint every N records (resume after interruption)
- Progress tracking with rich + tqdm
- Per-batch stats (tier hits, timing)
- Safe stop signal (Ctrl+C → graceful save)

For 250K-500K record monthly batches.
"""

import asyncio
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable

import polars as pl
from pydantic import BaseModel, Field

from backend.core.config import get_absolute_path, get_settings
from backend.core.pipeline import ClassificationPipeline, ProcessedCase, get_pipeline
from backend.data.file_io import (
    extract_case_text,
    extract_resolution_text,
    generate_output_path,
    read_file,
    validate_input_columns,
    write_output_file,
)
from backend.utils.logger import get_logger

log = get_logger(__name__)


# ============================================================
# Data Models
# ============================================================

class BatchStats(BaseModel):
    """Statistics from a batch processing run."""
    total_rows: int = 0
    processed: int = 0
    errors: int = 0

    tier_counts: dict[str, int] = Field(default_factory=lambda: defaultdict(int))
    closure_decided_by: dict[str, int] = Field(default_factory=lambda: defaultdict(int))
    confidence_tiers: dict[str, int] = Field(default_factory=lambda: defaultdict(int))
    needs_review_count: int = 0

    start_time: float = 0.0
    end_time: float = 0.0
    total_llm_calls_estimate: int = 0

    @property
    def elapsed_seconds(self) -> float:
        return (self.end_time or time.time()) - self.start_time

    @property
    def throughput_per_sec(self) -> float:
        if self.elapsed_seconds == 0:
            return 0.0
        return self.processed / self.elapsed_seconds

    def summary(self) -> str:
        """Human-readable summary."""
        lines = [
            f"Processed: {self.processed:,}/{self.total_rows:,}",
            f"Errors: {self.errors}",
            f"Elapsed: {self.elapsed_seconds:.1f}s",
            f"Throughput: {self.throughput_per_sec:.2f} rows/sec",
            "",
            "Tier distribution:",
        ]
        for tier, count in sorted(self.tier_counts.items()):
            pct = (count / max(self.processed, 1)) * 100
            lines.append(f"  {tier}: {count:,} ({pct:.1f}%)")
        lines.append("")
        lines.append("Closure decided by:")
        for source, count in sorted(self.closure_decided_by.items()):
            pct = (count / max(self.processed, 1)) * 100
            lines.append(f"  {source}: {count:,} ({pct:.1f}%)")
        lines.append("")
        lines.append("Confidence distribution:")
        for tier, count in sorted(self.confidence_tiers.items()):
            pct = (count / max(self.processed, 1)) * 100
            lines.append(f"  {tier}: {count:,} ({pct:.1f}%)")
        lines.append(f"  Needs review: {self.needs_review_count:,}")
        return "\n".join(lines)


# ============================================================
# Checkpoint Manager
# ============================================================

class CheckpointManager:
    """Saves progress so we can resume after interruption."""

    def __init__(self, checkpoint_path: Path):
        self.path = checkpoint_path
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def save(self, last_processed_index: int, partial_results: list[dict]) -> None:
        """Save progress."""
        data = {
            "last_processed_index": last_processed_index,
            "partial_results_count": len(partial_results),
            "timestamp": time.time(),
        }
        with open(self.path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

        # Save partial results separately as Parquet for fast resume
        if partial_results:
            df = pl.DataFrame(partial_results)
            df.write_parquet(self.path.with_suffix(".parquet"))

    def load(self) -> tuple[int, list[dict]]:
        """Load progress. Returns (last_index, partial_results)."""
        if not self.path.exists():
            return 0, []

        with open(self.path, encoding="utf-8") as f:
            data = json.load(f)

        last_idx = data["last_processed_index"]

        parquet_path = self.path.with_suffix(".parquet")
        partial = []
        if parquet_path.exists():
            df = pl.read_parquet(parquet_path)
            partial = df.to_dicts()

        log.info(f"Resumed from checkpoint: last_index={last_idx}, partial={len(partial)}")
        return last_idx, partial

    def clear(self) -> None:
        """Remove checkpoint files."""
        self.path.unlink(missing_ok=True)
        self.path.with_suffix(".parquet").unlink(missing_ok=True)


# ============================================================
# Batch Processor
# ============================================================

class BatchProcessor:
    """Processes a full file batch through the pipeline."""

    def __init__(self, pipeline: ClassificationPipeline | None = None):
        settings = get_settings()
        self.settings = settings
        self.pipeline = pipeline or get_pipeline()

        # Batching config
        self.batch_size = settings.data.batch.size
        self.parallel_batches = settings.data.batch.parallel_batches
        self.checkpoint_every = settings.data.batch.checkpoint_every

        # Output column names (from config)
        self.col_sector = settings.data.output_columns.sector
        self.col_category = settings.data.output_columns.category
        self.col_sub_category = settings.data.output_columns.sub_category
        self.col_root_cause = settings.data.output_columns.root_cause
        self.col_confidence = settings.data.output_columns.confidence
        self.col_closure = settings.data.output_columns.closure

        # Optional audit columns
        self.metadata_enabled = settings.data.output_metadata.enabled
        self.metadata_cols = settings.data.output_metadata.columns

        # Concurrency
        self._semaphore = asyncio.Semaphore(
            self.batch_size * self.parallel_batches
        )

    # ----------------------------------------------------------
    # Main entry point
    # ----------------------------------------------------------

    async def process_file(
        self,
        input_path: Path | str,
        output_path: Path | str | None = None,
        resume: bool = True,
        progress_callback: Callable[[BatchStats], None] | None = None,
    ) -> tuple[Path, BatchStats]:
        """
        Process an entire CRM file.

        Args:
            input_path: Path to Excel/CSV file
            output_path: Where to write (auto-generated if None)
            resume: If True, resume from checkpoint when available
            progress_callback: Optional callback called periodically

        Returns:
            (output_path, stats)
        """
        input_path = Path(input_path)
        if output_path is None:
            output_path = generate_output_path(input_path, suffix="enriched")
        else:
            output_path = Path(output_path)

        # ----- Load file -----
        df = read_file(input_path)

        # ----- Validate columns -----
        validation = validate_input_columns(df)
        for warning in validation["warnings"]:
            log.warning(warning)
        if not validation["valid"]:
            raise ValueError(
                f"Missing required columns: {validation['missing_required']}\n"
                f"Found: {validation['found_columns']}"
            )

        info_col = validation["resolved_info_field"]
        resolution_col = validation["resolved_resolution_field"]

        # ----- Checkpoint setup -----
        checkpoint_dir = get_absolute_path(self.settings.paths.cache_dir) / "checkpoints"
        checkpoint_path = checkpoint_dir / f"{input_path.stem}.json"
        ckpt = CheckpointManager(checkpoint_path)

        start_idx = 0
        partial_results: list[dict] = []
        if resume:
            start_idx, partial_results = ckpt.load()
            if start_idx > 0:
                log.info(f"Resuming from row {start_idx}, with {len(partial_results)} results so far")

        # ----- Stats -----
        stats = BatchStats(total_rows=len(df), start_time=time.time())
        stats.processed = start_idx

        # ----- Process in batches -----
        try:
            for batch_start in range(start_idx, len(df), self.batch_size):
                batch_end = min(batch_start + self.batch_size, len(df))
                batch_df = df[batch_start:batch_end]

                # Build tasks for this batch
                tasks = []
                row_dicts = batch_df.to_dicts()
                for row in row_dicts:
                    info_text = extract_case_text(row, info_col)
                    resolution_text = extract_resolution_text(row, resolution_col)
                    tasks.append(self._process_with_semaphore(info_text, resolution_text))

                # Run batch concurrently
                results = await asyncio.gather(*tasks, return_exceptions=True)

                # Collect results
                for row, result in zip(row_dicts, results, strict=False):
                    enriched_row = dict(row)  # Preserve all original columns
                    if isinstance(result, Exception):
                        log.error(f"Row failed: {result}")
                        stats.errors += 1
                        enriched_row[self.col_sector] = "Error"
                        enriched_row[self.col_category] = "Error"
                        enriched_row[self.col_sub_category] = "Error"
                        enriched_row[self.col_root_cause] = "Error"
                        enriched_row[self.col_confidence] = "0% [Error] ⚠"
                        enriched_row[self.col_closure] = "No"
                    else:
                        self._merge_result_into_row(enriched_row, result)
                        self._update_stats(stats, result)
                    partial_results.append(enriched_row)
                    stats.processed += 1

                # Checkpoint periodically
                if stats.processed % self.checkpoint_every < self.batch_size:
                    ckpt.save(stats.processed, partial_results)
                    log.info(
                        f"Checkpoint: {stats.processed:,}/{stats.total_rows:,} "
                        f"({stats.throughput_per_sec:.2f} rows/sec)"
                    )

                # Progress callback
                if progress_callback:
                    progress_callback(stats)

        except KeyboardInterrupt:
            log.warning("Interrupted by user — saving checkpoint")
            ckpt.save(stats.processed, partial_results)
            raise

        # ----- Done — write final output + clean checkpoint -----
        stats.end_time = time.time()

        # Convert results to DataFrame and write
        # Use schema=None to let Polars infer; convert all to string for safety
        output_df = pl.DataFrame(partial_results, infer_schema_length=None)
        write_output_file(output_df, output_path)

        ckpt.clear()
        log.info(f"\n{stats.summary()}")

        return output_path, stats

    # ----------------------------------------------------------
    # Internal helpers
    # ----------------------------------------------------------

    async def _process_with_semaphore(
        self, info_text: str, resolution_text: str
    ) -> ProcessedCase:
        """Run pipeline with semaphore-bounded concurrency."""
        async with self._semaphore:
            return await self.pipeline.process_case(info_text, resolution_text)

    def _merge_result_into_row(self, row: dict, result: ProcessedCase) -> None:
        """Add the 6 output columns (+ optional audit) to a row."""
        row[self.col_sector] = result.sector
        row[self.col_category] = result.category
        row[self.col_sub_category] = result.sub_category
        row[self.col_root_cause] = result.root_cause
        row[self.col_confidence] = result.confidence
        row[self.col_closure] = result.closure

        if self.metadata_enabled:
            if "processing_tier" in self.metadata_cols:
                row[self.metadata_cols["processing_tier"]] = result.processing_tier
            if "confidence_breakdown" in self.metadata_cols:
                row[self.metadata_cols["confidence_breakdown"]] = json.dumps(
                    result.confidence_breakdown, ensure_ascii=False
                )
            if "processed_at" in self.metadata_cols:
                from datetime import datetime
                row[self.metadata_cols["processed_at"]] = datetime.now().isoformat()

    def _update_stats(self, stats: BatchStats, result: ProcessedCase) -> None:
        """Update aggregate stats."""
        stats.tier_counts[result.processing_tier] += 1
        stats.closure_decided_by[result.closure_decided_by or "n/a"] += 1
        stats.confidence_tiers[result.confidence_tier or "Unknown"] += 1
        if result.needs_review:
            stats.needs_review_count += 1
        if result.processing_tier == "llm_required":
            stats.total_llm_calls_estimate += 1


# ============================================================
# Convenience function
# ============================================================

async def process_file(
    input_path: Path | str,
    output_path: Path | str | None = None,
    resume: bool = True,
    progress_callback: Callable[[BatchStats], None] | None = None,
) -> tuple[Path, BatchStats]:
    """High-level entry point."""
    processor = BatchProcessor()
    return await processor.process_file(
        input_path=input_path,
        output_path=output_path,
        resume=resume,
        progress_callback=progress_callback,
    )
