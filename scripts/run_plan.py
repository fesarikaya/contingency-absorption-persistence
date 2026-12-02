"""Run every job of a plan in order, skipping finished jobs (safe to restart after an interruption).

Examples:
    python scripts/run_plan.py --study 1 --plan pilot
    python scripts/run_plan.py --study 2 --plan main
    python scripts/run_plan.py --study 1 --plan smoke --preset smoke --device cpu
"""
import argparse
import traceback

import os as _os
import sys as _sys

_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))  # scripts/ on the path
import _common  # noqa: E402  (adds the repository root, sets the MPS fallback)
import run_study1
import run_study2
from configs import study1, study2

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--study", type=int, required=True, choices=[1, 2])
    ap.add_argument("--plan", required=True)
    ap.add_argument("--preset", default="main")
    ap.add_argument("--device", default="auto", choices=["auto", "mps", "cpu"])
    ap.add_argument("--stop_on_error", action="store_true")
    a = ap.parse_args()
    jobs = (study1 if a.study == 1 else study2).plan(a.plan)
    print(f"{len(jobs)} jobs in plan '{a.plan}' (study {a.study})")
    failed = []
    for i, job in enumerate(jobs):
        print(f"\n=== job {i + 1}/{len(jobs)}: {job}")
        try:
            preset = job.pop("preset", a.preset)  # a plan may fix the preset per job (regime pilot)
            if a.study == 1:
                run_study1.run(preset=preset, plan=a.plan, device=a.device, **job)
            else:
                run_study2.run(preset=preset, plan=a.plan, device=a.device, **job)
        except Exception as e:  # keep going; the failure is logged in the registry
            traceback.print_exc()
            _common.register({"run_id": str(job), "study": a.study, "plan": a.plan, "status": f"failed: {e!r}"[:300]})
            failed.append(job)
            if a.stop_on_error:
                raise
    print(f"\nfinished; {len(failed)} failed: {failed}")
    if failed:  # a non-zero exit stops a chain of commands joined by &&
        _sys.exit(1)
