"""Paper Table G2: compute time by experiment stage, from the run registry.
Usage: python scripts/paper/compute_time.py [results/registry.csv]

results/registry.csv is a copy of runs/registry.csv, which scripts/run_plan.py appends to at every start, finish and
failure of a run. The duration of a run is the time between its 'started' row and the next 'done' row of the same run
id. Every 'done' row counts as one completed run.
"""
import sys
import numpy as np, pandas as pd

REG = sys.argv[1] if len(sys.argv) > 1 else "results/registry.csv"
r = pd.read_csv(REG, parse_dates=["time"])
print("statuses:", r.status.value_counts().to_dict(), "| devices:", r.device.value_counts().to_dict())

done = []
open_start = {}
for row in r.itertuples(index=False):
    if row.status == "started":
        open_start[row.run_id] = row
    elif row.status == "done":
        s = open_start.pop(row.run_id, None)
        if s is None:
            raise SystemExit(f"'done' without 'started': {row.run_id}")
        done.append({"run_id": row.run_id, "study": row.study, "plan": row.plan,
                     "seconds": (row.time - s.time).total_seconds()})
d = pd.DataFrame(done)
print(f"completed runs {len(d)}; unfinished starts {len(open_start)}; repeated run ids among completed runs:",
      d.run_id.duplicated().sum(), "in plans", sorted(d[d.run_id.duplicated(keep=False)].plan.unique()))

STAGES = [
    ("Study 1, checks, calibration and pilots", lambda x: (x.study == 1) & x.plan.isin(
        ["smoke", "check", "adhoc", "regime", "dose", "pilot", "sftcal", "sgdcal", "sgdcal_ext"])),
    ("Study 1, main plan", lambda x: (x.study == 1) & (x.plan == "main")),
    ("Study 1, second proxy behaviour", lambda x: (x.study == 1) & (x.plan == "proxy2")),
    ("Study 1, SGD exploratory arm", lambda x: (x.study == 1) & (x.plan == "sgd")),
    ("Study 1b, pilot and smoke test", lambda x: (x.study == 1) & x.plan.isin(["smoke1b", "rppilot", "rpcal"])),
    ("Study 1b, Y1 (R)", lambda x: (x.plan == "y1") & ~x.run_id.str.endswith("_rp")),
    ("Study 1b, Y1 (R')", lambda x: (x.plan == "y1") & x.run_id.str.endswith("_rp")),
    ("Study 1b, Y2", lambda x: x.plan == "y2"),
    ("Study 1b, R1", lambda x: x.plan == "r1"),
    ("Study 1b, exploration (Study 1 models, R')", lambda x: x.plan == "y1rp_explore"),
    ("unreported second study (Appendix F.5)", lambda x: x.study == 2),
]

def mmss(s):
    s = int(round(s)); return f"{s // 60} min {s % 60:02d} s" if s >= 60 else f"{s} s"

def hhmm(s):
    m = int(round(s / 60)); return f"{m // 60} h {m % 60:02d} min"

used = np.zeros(len(d), bool)
print(f"\n{'stage':45s} {'runs':>5s}  {'median (min to max)':32s} {'total':>12s}")
for name, f in STAGES:
    m = f(d).values
    if (used & m).any():
        raise SystemExit(f"stage overlap: {name}")
    used |= m
    x = d[m].seconds
    if len(x) == 0:
        print(f"{name:45s} {0:5d}"); continue
    print(f"{name:45s} {len(x):5d}  {mmss(x.median()) + ' (' + mmss(x.min()) + ' to ' + mmss(x.max()) + ')':32s} {hhmm(x.sum()):>12s}")
if not used.all():
    print("runs in no stage:", d[~used].groupby(["study", "plan"]).size().to_dict())
print(f"{'total':45s} {len(d):5d}  {'':32s} {hhmm(d.seconds.sum()):>12s}")
full = d[(d.study == 1) & (d.plan.isin(["main", "proxy2", "y2", "r1"]) | ((d.plan == "y1") & ~d.run_id.str.endswith("_rp")))]
sft = d[d.plan.isin(["sgd", "y1rp_explore"]) | ((d.plan == "y1") & d.run_id.str.endswith("_rp"))]
print(f"\nfull runs in the confirmatory plans of Studies 1 and 1b: {len(full)}, median {mmss(full.seconds.median())} "
      f"({mmss(full.seconds.min())} to {mmss(full.seconds.max())})")
print(f"safety-SFT-only runs from an existing checkpoint (sgd, y1 R', exploration): {len(sft)}, median {mmss(sft.seconds.median())} "
      f"({mmss(sft.seconds.min())} to {mmss(sft.seconds.max())})")
