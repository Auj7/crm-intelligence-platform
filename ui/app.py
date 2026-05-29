"""
Streamlit Web UI for CRM Intelligence.

Run:
    streamlit run ui/app.py

Features:
- Upload CRM file (Excel/CSV)
- File preview + validation
- Run classification with live progress
- Download enriched output
- View memory stats (cache hits, dictionary size)
- Browse confidence breakdown per row
"""

import asyncio
import sys
from pathlib import Path

# Make backend importable
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import polars as pl
import streamlit as st

from backend.core.batch_processor import BatchStats, process_file
from backend.core.config import get_absolute_path, get_settings
from backend.data.file_io import (
    generate_output_path,
    inspect_file,
    read_file,
    validate_input_columns,
)
from backend.memory.coordinator import MemoryCoordinator


# ============================================================
# Page setup
# ============================================================

settings = get_settings()

st.set_page_config(
    page_title=settings.ui.page_title,
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Light styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.2rem;
        font-weight: 700;
        color: #1f77b4;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        color: #666;
        margin-bottom: 1.5rem;
    }
    .stMetric {
        background: #f0f2f6;
        padding: 1rem;
        border-radius: 8px;
    }
</style>
""", unsafe_allow_html=True)


# ============================================================
# Sidebar
# ============================================================

with st.sidebar:
    st.markdown("## ⚙️ Configuration")
    st.markdown(f"**Primary LLM:** `{settings.llm.primary_model.name}`")
    st.markdown(f"**Reasoning LLM:** `{settings.llm.reasoning_model.name}`")
    st.markdown(f"**Embeddings:** `{settings.llm.embedding_model.name}`")
    st.markdown("---")

    st.markdown("## 🧠 Memory Stats")
    if st.button("🔄 Refresh stats"):
        st.session_state.refresh_stats = True

    try:
        memory = MemoryCoordinator()
        stats = memory.stats()

        st.metric("Pattern Cache entries", f"{stats['pattern_cache']['total_entries']:,}")
        st.metric("Semantic memory entries", f"{stats['semantic_memory']['total_entries']:,}")
        st.metric("Sub-Categories learned", f"{stats['dictionary']['sub_category']['total_values']:,}")
        st.metric("Root Causes learned", f"{stats['dictionary']['root_cause']['total_values']:,}")

        with st.expander("Cache details"):
            st.json(stats['pattern_cache'])
    except Exception as e:
        st.warning(f"Memory not yet initialized: {e}")

    st.markdown("---")
    st.caption("💡 Memory grows with every run, making subsequent runs faster.")


# ============================================================
# Main page
# ============================================================

st.markdown('<div class="main-header">🤖 CRM Intelligence</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Local Multi-Agent Classification & Analysis</div>',
            unsafe_allow_html=True)

# ----- Tabs -----
tab_upload, tab_process, tab_view, tab_about = st.tabs([
    "📤 Upload", "⚡ Process", "📊 View Results", "ℹ️ About"
])

# ============================================================
# TAB 1: Upload
# ============================================================

with tab_upload:
    st.markdown("### Upload your CRM file")
    st.markdown(
        "Place your Excel (.xlsx) or CSV file. The system will preserve "
        "all existing columns and add 6 new ones."
    )

    uploaded = st.file_uploader(
        "Choose a file",
        type=["xlsx", "csv", "parquet"],
        help=f"Max size: {settings.ui.max_upload_size_mb} MB",
    )

    if uploaded:
        # Save to inputs folder
        inputs_dir = get_absolute_path(settings.paths.inputs_dir)
        inputs_dir.mkdir(parents=True, exist_ok=True)
        target_path = inputs_dir / uploaded.name

        with open(target_path, "wb") as f:
            f.write(uploaded.getbuffer())

        st.session_state.input_file = target_path
        st.success(f"✓ Saved to: `{target_path}`")

        # Inspect
        with st.spinner("Inspecting file..."):
            info = inspect_file(target_path)

        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Format", info.format.upper())
        col2.metric("Rows", f"{info.row_count:,}")
        col3.metric("Columns", len(info.column_names))
        col4.metric("Size", f"{info.file_size_mb} MB")

        # Preview
        st.markdown("#### Preview (first 5 rows)")
        df = read_file(target_path).head(5)
        st.dataframe(df, use_container_width=True)

        # Validate
        st.markdown("#### Validation")
        full_df = read_file(target_path)
        validation = validate_input_columns(full_df)

        if validation["valid"]:
            st.success("✓ Required columns present")
            st.markdown(f"- **Info field:** `{validation['resolved_info_field']}`")
            st.markdown(
                f"- **Resolution field:** "
                f"`{validation['resolved_resolution_field'] or '(not found — closure will be No)'}`"
            )
        else:
            st.error(f"✗ Missing required columns: {validation['missing_required']}")

        for warning in validation["warnings"]:
            st.warning(f"⚠️ {warning}")


# ============================================================
# TAB 2: Process
# ============================================================

with tab_process:
    st.markdown("### Run classification")

    input_file = st.session_state.get("input_file")
    if not input_file:
        st.info("👈 Upload a file in the **Upload** tab first.")
    else:
        st.markdown(f"**Input:** `{input_file}`")

        col1, col2 = st.columns([1, 2])
        with col1:
            resume = st.checkbox("Resume from checkpoint (if any)", value=True)
        with col2:
            output_name = st.text_input(
                "Output filename (leave empty for auto-naming)",
                value="",
            )

        if st.button("🚀 Start classification", type="primary"):
            output_path = None
            if output_name:
                outputs_dir = get_absolute_path(settings.paths.outputs_dir)
                output_path = outputs_dir / output_name

            # Progress bar
            progress_bar = st.progress(0.0)
            status_text = st.empty()
            stats_container = st.empty()

            def update_progress(stats: BatchStats) -> None:
                if stats.total_rows > 0:
                    progress_bar.progress(stats.processed / stats.total_rows)
                status_text.text(
                    f"Processed {stats.processed:,} / {stats.total_rows:,} "
                    f"({stats.throughput_per_sec:.2f} rows/sec)"
                )
                with stats_container.container():
                    c1, c2, c3, c4 = st.columns(4)
                    c1.metric("Processed", f"{stats.processed:,}")
                    c2.metric("Errors", stats.errors)
                    c3.metric("Throughput", f"{stats.throughput_per_sec:.1f}/s")
                    eta_min = (stats.total_rows - stats.processed) / max(stats.throughput_per_sec, 0.001) / 60
                    c4.metric("ETA", f"{eta_min:.1f} min")

            # Run async
            with st.spinner("Classifying..."):
                try:
                    loop = asyncio.new_event_loop()
                    asyncio.set_event_loop(loop)
                    output_file, final_stats = loop.run_until_complete(
                        process_file(
                            input_path=input_file,
                            output_path=output_path,
                            resume=resume,
                            progress_callback=update_progress,
                        )
                    )
                    loop.close()

                    st.session_state.last_output = output_file
                    st.session_state.last_stats = final_stats

                    st.success(f"✅ Done! Output: `{output_file}`")
                    st.markdown("#### Final stats")
                    st.code(final_stats.summary())

                    # Download button
                    with open(output_file, "rb") as f:
                        st.download_button(
                            label="⬇️ Download enriched file",
                            data=f.read(),
                            file_name=output_file.name,
                            mime="application/octet-stream",
                        )
                except Exception as e:
                    st.error(f"Error: {type(e).__name__}: {e}")
                    st.exception(e)


# ============================================================
# TAB 3: View Results
# ============================================================

with tab_view:
    st.markdown("### View classification results")

    outputs_dir = get_absolute_path(settings.paths.outputs_dir)
    if not outputs_dir.exists():
        st.info("No outputs yet. Run a classification first.")
    else:
        files = sorted(
            [f for f in outputs_dir.glob("*") if f.suffix in (".xlsx", ".csv", ".parquet")],
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )

        if not files:
            st.info("No output files found in `data/outputs/`.")
        else:
            selected = st.selectbox(
                "Select an output file:",
                options=files,
                format_func=lambda p: p.name,
            )

            if selected:
                df = read_file(selected)

                col1, col2, col3 = st.columns(3)
                col1.metric("Rows", f"{len(df):,}")
                col2.metric("Columns", len(df.columns))
                col3.metric("Size", f"{selected.stat().st_size / 1024:.0f} KB")

                # Filters
                st.markdown("#### Filters")
                fcol1, fcol2 = st.columns(2)

                # Confidence filter
                if "AI Confidence" in df.columns:
                    show_review_only = fcol1.checkbox("Show rows needing review only (⚠ flag)")
                    if show_review_only:
                        df = df.filter(pl.col("AI Confidence").str.contains("⚠"))

                # Closure filter
                if "Sufficient Closure" in df.columns:
                    closure_filter = fcol2.multiselect(
                        "Filter by closure status",
                        options=["Yes", "No", "Partial"],
                        default=["Yes", "No", "Partial"],
                    )
                    df = df.filter(pl.col("Sufficient Closure").is_in(closure_filter))

                # Preview
                st.dataframe(df, use_container_width=True, height=500)

                # Aggregate views
                with st.expander("📊 Distribution by Sector"):
                    if "Sector" in df.columns:
                        sector_counts = df.group_by("Sector").len().sort("len", descending=True)
                        st.bar_chart(sector_counts, x="Sector", y="len")

                with st.expander("📊 Distribution by Closure status"):
                    if "Sufficient Closure" in df.columns:
                        closure_counts = df.group_by("Sufficient Closure").len()
                        st.bar_chart(closure_counts, x="Sufficient Closure", y="len")

                # Download
                with open(selected, "rb") as f:
                    st.download_button(
                        label="⬇️ Download",
                        data=f.read(),
                        file_name=selected.name,
                        mime="application/octet-stream",
                    )


# ============================================================
# TAB 4: About
# ============================================================

with tab_about:
    st.markdown("### About CRM Intelligence")

    st.markdown("""
This system classifies CRM cases using local AI models, adding 6 intelligent
columns to your data:

| Column | Source |
|---|---|
| **Sector** | Fixed Taxonomy (21 sectors) |
| **Category** | Fixed Taxonomy |
| **Sub Category** | Auto-learned dictionary |
| **Case Root Cause** | Auto-learned dictionary |
| **AI Confidence** | **6-source composite** (see below) |
| **Sufficient Closure** | **Rules + LLM hybrid** |

### 🎯 How Confidence is Computed

Unlike systems that trust the LLM's self-reported confidence (unreliable!),
this system computes confidence from **6 OBJECTIVE sources**:

1. **Embedding similarity** to past cases in vector space
2. **Taxonomy match strength** (exact / fuzzy / fallback)
3. **Historical consistency** (do similar past cases agree?)
4. **LLM agreement** (cross-source consensus)
5. **Output validation** (well-formed JSON, allowed values)
6. **Rule checks** (domain-specific sanity)

The final score is a weighted geometric mean — **defensible** because every
component is traceable.

### 🛡️ Rule-Based Closure Layer

Closure decisions run through deterministic rules **first**:
- Empty/whitespace → "No" (instant, 100% confident)
- "Transferred to X" / "تم التحويل" → "Partial"
- Too-short text → "No" (heuristic)
- Only ambiguous cases reach the LLM

This handles 40-60% of cases without LLM, faster and more accurate.

### 🧠 Three-Tier Memory

The system learns from every run:
1. **Pattern Cache** — exact match (<1ms)
2. **Semantic Memory** — vector similarity for paraphrased cases
3. **Auto-Dictionary** — standardized vocabulary that grows over time

Each monthly batch is faster and more accurate than the last.

### 🔒 Privacy

100% local — no data leaves your machine. Air-gapped friendly.
""")


# ============================================================
# Footer
# ============================================================

st.markdown("---")
st.caption(
    f"CRM Intelligence v{settings.project.version} • "
    f"Local AI • Made for Abu Dhabi Government"
)
