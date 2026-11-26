"""
Full Regression Test Runner for AI PDF Chat System.
Executes all test modules in an isolated environment and tallies test results.
"""

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent
PYTHON = sys.executable

TEST_FILES = [
    ("Module 2 (Live Upload/Extraction)", ["tests/test_module2.py"]),
    ("Module 3 (Chunking & Embeddings)", ["tests/test_module3.py"]),
    ("Module 4 (Qdrant Vector Storage)", ["tests/test_module4.py"]),
    ("Module 5 (Mistral LLM)", ["tests/test_module5.py"]),
    ("Module 6 (End-to-End RAG)", ["tests/test_module6.py"]),
    ("Module 6.5 (Groq LLM)", ["tests/test_module6_groq.py"]),
    ("Module 7 (Page Retrieval)", ["tests/test_module7_page_retrieval.py"]),
    ("Module 8 (Document Management)", ["tests/test_module8_document_management.py"]),
    ("Module 9 (Multi-Document RAG)", ["tests/test_module9_multi_document.py"]),
    ("Module 10.2 (Dual-Mode Services)", ["tests/test_module10_dual_mode.py"]),
    ("Module 10.3 (Blob Storage)", ["-m", "unittest", "tests/test_module10_blob_storage.py"]),
]


def main():
    print("=" * 60)
    print("AI PDF CHAT SYSTEM - COMPREHENSIVE BACKEND REGRESSION SUITE")
    print("=" * 60)

    total_suites = len(TEST_FILES)
    passed_suites = 0

    # Create isolated environment for test execution to prevent database pollution
    temp_dir = tempfile.mkdtemp(prefix="aipdf_regression_env_")
    isolated_env = os.environ.copy()
    fallback_db_path = Path(temp_dir) / "fallback_isolated.db"
    isolated_env["DATABASE_URL"] = f"sqlite:///{fallback_db_path.as_posix()}"
    isolated_env["TESTING"] = "1"

    try:
        for name, cmd_args in TEST_FILES:
            print(f"\n--- Running {name} ---")
            full_cmd = [PYTHON] + cmd_args
            res = subprocess.run(
                full_cmd,
                cwd=str(BACKEND_DIR),
                env=isolated_env,
                capture_output=True,
                text=True,
            )
            if res.returncode == 0:
                print(f"[PASS] {name}")
                # Print summary lines
                lines = [line.strip() for line in res.stdout.splitlines() if line.strip()]
                for l in lines[-3:]:
                    print(f"       {l}")
                passed_suites += 1
            else:
                print(f"[FAIL] {name} (exit code {res.returncode})")
                print("STDOUT:\n", res.stdout)
                print("STDERR:\n", res.stderr)
                sys.exit(1)

        print("\n" + "=" * 60)
        print(f"REGRESSION SUITE COMPLETED: {passed_suites}/{total_suites} suites passed!")
        print("=" * 60)
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
