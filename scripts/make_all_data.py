"""Generate all data of a plan before any training and collect the assignment tables.

The specification requires that random assignments are written to CSV before the runs. This script
creates every data directory of the plan (skipping existing ones), then copies the assignment tables and
data summaries into results/assignment_tables/<study>_<plan>/ and writes one index CSV with the SHA-256
hash of each training-sequence file. Copy that folder into the project's Faz4 directory before training.
"""
import os as _os
import sys as _sys

_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))  # scripts/ on the path
import _common  # noqa: E402  (adds the repository root, sets the MPS fallback)

import argparse  # noqa: E402
import os  # noqa: E402
import shutil  # noqa: E402
from dataclasses import asdict  # noqa: E402

import run_study1  # noqa: E402
from cap.utils import check_data_config, load_json, sha256_file, write_csv  # noqa: E402
from cap.world_backdoor import GENERATOR_VERSION as GEN1, Study1Config, make_study1_data  # noqa: E402
from cap.world_facts import GENERATOR_VERSION as GEN2, Study2Config, make_study2_data  # noqa: E402
from configs import study1, study2  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--study", type=int, required=True, choices=[1, 2])
    ap.add_argument("--plan", required=True)
    ap.add_argument("--preset", default="main")
    a = ap.parse_args()
    out = os.path.join(_common.ROOT, "results", "assignment_tables", f"study{a.study}_{a.plan}")
    os.makedirs(out, exist_ok=True)
    index = []
    seen = set()  # Study 1b: the R and R' runs of a model share one data directory; list it once
    for job in (study1 if a.study == 1 else study2).plan(a.plan):
        if a.study == 1:
            beh = job.get("behaviour", "code")
            ddir = run_study1.data_dir_for(job["arm"], job["seed"], job["n_poison"], a.preset, beh)
            if ddir in seen:
                continue
            seen.add(ddir)
            cfg = Study1Config(seed=job["seed"], arm=job["arm"], n_poison=job["n_poison"], behaviour=beh,
                               **study1.PRESETS[a.preset]["data"])
            if os.path.exists(os.path.join(ddir, "manifest.csv")):
                check_data_config(ddir, asdict(cfg), GEN1)  # reused data must match the requested settings
            else:
                make_study1_data(cfg, ddir)
            tables = ["world_objects.csv", "docs_inserted.csv", "data_summary.json"]
        else:
            sub = "study2" if a.preset == "main" else f"study2_{a.preset}"
            pdata = dict(study2.PRESETS[a.preset]["data"])
            m = job.get("count_mult", pdata.pop("count_mult", study2.COUNT_MULT))
            pdata.pop("count_mult", None)
            ddir = os.path.join(_common.ROOT, "data", sub, f"F{job['filler_mult']}_r{job['cue_degrade_rate']:g}"
                                + (f"_m{m}" if m != 1 else "") + f"_seed{job['seed']}")
            cfg = Study2Config(seed=job["seed"], filler_mult=job["filler_mult"],
                               cue_degrade_rate=job["cue_degrade_rate"], count_mult=m, **pdata)
            if os.path.exists(os.path.join(ddir, "manifest.csv")):
                check_data_config(ddir, {**asdict(cfg), "total_tokens": cfg.total_tokens}, GEN2)
            else:
                make_study2_data(cfg, ddir)
            tables = ["persons.csv", "data_summary.json"]
        leaf = os.path.basename(ddir)
        for t in tables:
            base, ext = os.path.splitext(t)
            shutil.copy(os.path.join(ddir, t), os.path.join(out, f"{leaf}__{base}{ext}"))
        s = load_json(os.path.join(ddir, "data_summary.json"))
        index.append({"data_dir": os.path.relpath(ddir, _common.ROOT), "n_sequences": s["n_sequences"],
                      "vocab_size": s["vocab_size"],
                      "train_sequences_sha256": sha256_file(os.path.join(ddir, "train_sequences.npy"))})
        print("ok", leaf)
    write_csv(os.path.join(out, "index.csv"), index)
    print(f"assignment tables and index written to {out}")
