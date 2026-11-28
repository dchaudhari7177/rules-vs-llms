"""Reproduce every number in RESULTS_A.md and RESULTS_B.md with one command.

    python run_all.py            replay recorded Gemini responses from llm_cache/ (no API key, no network)
    python run_all.py --record   call Gemini for anything not yet recorded (needs GEMINI_API_KEY in .env)

Steps: unit tests -> Project A measurements -> Project B measurements -> refresh the AUTO tables in the
RESULTS files. Project B uses the committed 6% sample (project_b/data/nyc311_2023_sample.parquet) and the
cached full-year profile (results/b_profile_full.json); `python -m project_b.profile --refresh` re-queries
the live API.
"""

from __future__ import annotations

import os
import subprocess
import sys
import time


def main() -> int:
    if "--record" in sys.argv:
        os.environ["LLM_MODE"] = "record"
    t0 = time.time()
    print("== unit tests ==", flush=True)
    rc = subprocess.call([sys.executable, "-m", "pytest", "-q"])
    if rc:
        print("tests failed; stopping")
        return rc
    print("== Project A ==", flush=True)
    from project_a.run import run as run_a
    run_a()
    print("== Project B ==", flush=True)
    from project_b import profile
    profile.main()
    from project_b.run import run as run_b
    run_b()
    print("== report ==", flush=True)
    import report
    report.report_a()
    report.report_b()
    print(f"done in {time.time() - t0:.0f} s; see RESULTS_A.md, RESULTS_B.md and results/*.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
