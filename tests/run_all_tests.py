"""
Run all phase tests in order.

Usage:
    python -m tests.run_all_tests
"""

import sys
import subprocess
from pathlib import Path


PHASES = [
    ("Phase 1: Foundation + Config", "tests.test_phase1"),
    ("Phase 2: Three-tier Memory", "tests.test_phase2"),
    ("Phase 3: LLM Client + Agents", "tests.test_phase3"),
    ("Phase 4: Confidence Scorer + Closure Rules", "tests.test_phase4"),
    ("Phase 5: Pipeline + Batch + I/O", "tests.test_phase5"),
]


def main() -> int:
    """Run each phase test as a subprocess and aggregate results."""
    root = Path(__file__).resolve().parent.parent

    results = []
    print("\n" + "=" * 70)
    print("  🚀 CRM Intelligence — Full Test Suite")
    print("=" * 70)

    for phase_name, module in PHASES:
        print(f"\n\n▶▶▶  {phase_name}")
        print("─" * 70)

        result = subprocess.run(
            [sys.executable, "-m", module],
            cwd=root,
            capture_output=False,
        )
        results.append((phase_name, result.returncode == 0))

    # Summary
    print("\n\n" + "=" * 70)
    print("  📋 FINAL SUMMARY")
    print("=" * 70)
    passed = sum(1 for _, ok in results if ok)
    total = len(results)

    for name, ok in results:
        status = "✅ PASS" if ok else "❌ FAIL"
        print(f"  {status}  {name}")

    print("=" * 70)
    print(f"  {passed}/{total} phases passed")
    print("=" * 70)

    if passed == total:
        print("\n🎉 ALL PHASES PASSED — System ready for production use!")
        print("\nNext steps:")
        print("  1. Ensure Ollama is running: ollama serve")
        print("  2. Pull models: ollama pull qwen2.5:32b-instruct-q4_K_M")
        print("                  ollama pull deepseek-r1:32b-qwen-distill-q4_K_M")
        print("  3. Launch UI: streamlit run ui/app.py")
        print("     OR CLI:    python scripts/run_classification.py data/inputs/your_file.xlsx")
        return 0
    else:
        print(f"\n⚠️  {total - passed} phase(s) failed — review output above.")
        return 1


if __name__ == "__main__":
    sys.exit(main())
