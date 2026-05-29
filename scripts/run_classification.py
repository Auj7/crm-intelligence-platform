"""
CLI script — process a CRM file end-to-end.

Usage:
    python scripts/run_classification.py data/inputs/cases.xlsx
    python scripts/run_classification.py data/inputs/cases.xlsx --output data/outputs/result.xlsx
    python scripts/run_classification.py data/inputs/cases.csv --no-resume
"""

import argparse
import asyncio
import sys
from pathlib import Path

from rich.console import Console
from rich.live import Live
from rich.table import Table

# Make package importable when run as script
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend.core.batch_processor import BatchStats, process_file  # noqa: E402
from backend.data.file_io import inspect_file  # noqa: E402
from backend.utils.logger import get_logger  # noqa: E402

log = get_logger(__name__)
console = Console()


def render_stats_table(stats: BatchStats) -> Table:
    """Build a live-updating stats table."""
    table = Table(title="CRM Classification Progress", show_header=True)
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="green")

    table.add_row("Total rows", f"{stats.total_rows:,}")
    table.add_row("Processed", f"{stats.processed:,}")
    table.add_row("Errors", f"{stats.errors:,}")
    table.add_row("Elapsed", f"{stats.elapsed_seconds:.1f}s")
    table.add_row("Throughput", f"{stats.throughput_per_sec:.2f} rows/sec")

    pct = (stats.processed / max(stats.total_rows, 1)) * 100
    table.add_row("Progress", f"{pct:.1f}%")

    if stats.processed > 0:
        remaining = stats.total_rows - stats.processed
        eta_sec = remaining / max(stats.throughput_per_sec, 0.001)
        eta_min = eta_sec / 60
        table.add_row("ETA", f"{eta_min:.1f} min")

    # Tier breakdown
    if stats.tier_counts:
        tier_str = ", ".join(
            f"{t}={c}" for t, c in sorted(stats.tier_counts.items())
        )
        table.add_row("Tier hits", tier_str)

    return table


async def main(args: argparse.Namespace) -> int:
    input_path = Path(args.input).resolve()
    if not input_path.exists():
        console.print(f"[red]✗ Input file not found: {input_path}[/red]")
        return 1

    # Inspect
    console.print(f"\n[cyan]Inspecting:[/cyan] {input_path.name}")
    info = inspect_file(input_path)
    console.print(f"  Format: {info.format.upper()}")
    console.print(f"  Rows:   {info.row_count:,}")
    console.print(f"  Cols:   {len(info.column_names)}")
    console.print(f"  Size:   {info.file_size_mb} MB")
    console.print()

    if not args.yes:
        confirm = input("Proceed? (y/N): ").strip().lower()
        if confirm != "y":
            console.print("[yellow]Aborted.[/yellow]")
            return 0

    # Process with live progress
    stats_holder = [None]

    def update_callback(stats: BatchStats) -> None:
        stats_holder[0] = stats

    output_path = Path(args.output).resolve() if args.output else None

    console.print("\n[cyan]Starting classification pipeline...[/cyan]\n")

    with Live(render_stats_table(BatchStats(total_rows=info.row_count)),
              refresh_per_second=2, console=console) as live:
        async def track():
            while stats_holder[0] is None or stats_holder[0].end_time == 0:
                if stats_holder[0]:
                    live.update(render_stats_table(stats_holder[0]))
                await asyncio.sleep(0.5)

        track_task = asyncio.create_task(track())

        try:
            output_file, final_stats = await process_file(
                input_path=input_path,
                output_path=output_path,
                resume=not args.no_resume,
                progress_callback=update_callback,
            )
        finally:
            track_task.cancel()
            try:
                await track_task
            except asyncio.CancelledError:
                pass

        # Final update
        live.update(render_stats_table(final_stats))

    console.print(f"\n[green]✓ Done![/green]")
    console.print(f"[green]Output:[/green] {output_file}")
    console.print(f"\n{final_stats.summary()}")
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Process a CRM file through the classification pipeline.")
    parser.add_argument("input", help="Path to input file (.xlsx, .csv, .parquet)")
    parser.add_argument("--output", "-o", help="Output file path (auto-generated if not specified)")
    parser.add_argument("--no-resume", action="store_true", help="Don't resume from checkpoint")
    parser.add_argument("--yes", "-y", action="store_true", help="Skip confirmation prompt")
    args = parser.parse_args()

    sys.exit(asyncio.run(main(args)))
