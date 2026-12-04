"""Tables for Fig. 17 from the BSE runs (results/runs.csv, one row per run of src/main.rs).

A configuration is a set of runs with the same settings (rtol, start bond, caps, split order, bubble tolerance):
contraction time as the minimum over its runs, peak memory and error as the maximum. At rtol <= 1e-10 only runs whose
bubble is at least ten times more accurate than rtol are used. A configuration is on target if its error is at most
2 rtol. Per rtol, `summary.csv` lists the fastest monolith on target (start bonds scanned) and the patched
configuration on target with the least memory; `configs.csv` lists every configuration on target.
    python3 scripts/summarize.py [RUNS.csv] [OUTDIR]        (defaults: results/runs.csv, results)
"""
import csv
import math
import re
import sys
from collections import defaultdict

runs = sys.argv[1] if len(sys.argv) > 1 else "results/runs.csv"
outdir = sys.argv[2] if len(sys.argv) > 2 else "results"
SETTINGS = ("rtol", "initial_max_bond", "cap", "cap_right", "split", "bubble_tol")

groups = defaultdict(list)
for r in csv.DictReader(open(runs)):
    rt = float(r["rtol"])
    if not all(math.isfinite(float(r[k])) for k in ("rel_l2", "contract_peak_gib", "preweight_s", "join_s")):
        continue
    if rt <= 1e-10 and float(r["bubble_tol"]) > rt / 10 * (1 + 1e-12):
        continue
    groups[tuple(r[k] for k in SETTINGS)].append(r)

configs = []
for rs in groups.values():
    r = rs[0]
    mono = int(r["cap"]) >= int(r["root_bond_left"]) and int(r["cap_right"]) >= int(r["root_bond_right"])
    frac = re.search(r"_f([0-9.]+)_", r["label"])
    configs.append(dict(rtol=r["rtol"], ib=int(r["initial_max_bond"]), kind="mono" if mono else f"f{frac[1]}",
                        order="mono" if mono else r["split"], reps=len(rs), label=r["label"],
                        root_gamma=int(r["root_bond_left"]), root_f=int(r["root_bond_right"]), machine=r["machine"],
                        t=min(float(x["preweight_s"]) + float(x["join_s"]) for x in rs),
                        t_total=min(sum(float(x[k]) for k in ("partition_s", "preweight_s", "join_s")) for x in rs),
                        mem=max(float(x["contract_peak_gib"]) for x in rs),
                        process_mem=max(float(x["peak_rss_gib"]) for x in rs),
                        err=max(float(x["rel_l2"]) for x in rs),
                        pairs=int(r["pairs"]), patches_gamma=int(r["left_patches"]), patches_f=int(r["right_patches"]),
                        bond_gamma=int(r["left_bond"]), bond_f=int(r["right_bond"]), out_rank=int(r["output_rank"])))

by = defaultdict(list)
for c in configs:
    if c["err"] <= 2 * float(c["rtol"]):
        by[c["rtol"]].append(c)
summary, ok_all = [], []
for rt, ok in sorted(by.items(), key=lambda kv: -float(kv[0])):
    monos = [c for c in ok if c["kind"] == "mono"]
    patched = [c for c in ok if c["kind"] != "mono"]
    ref = min(monos, key=lambda c: c["t"]) if monos else None
    lean = min(patched, key=lambda c: c["mem"]) if patched else None
    row = dict(rtol=rt, f_bond=ok[0]["root_f"], gamma_bond=ok[0]["root_gamma"], mono_on_target=bool(ref))
    if ref:
        row.update(mono_t=ref["t"], mono_mem=ref["mem"], mono_err=ref["err"], mono_ib=ref["ib"])
    if lean:
        row.update(lean_t=lean["t"], lean_mem=lean["mem"], lean_err=lean["err"], lean_kind=lean["kind"],
                   lean_order=lean["order"], lean_ib=lean["ib"], lean_pairs=lean["pairs"])
        if ref:
            row.update(ratio_mem=lean["mem"] / ref["mem"], ratio_t=lean["t"] / ref["t"])
    summary.append(row)
    ok_all += [dict(c, mono_t=ref["t"] if ref else "", mono_mem=ref["mem"] if ref else "") for c in ok]
    print(f"rtol {rt:6s} F bond {row['f_bond']:5d} | monolith {row.get('mono_t', math.nan):8.1f} s "
          f"{row.get('mono_mem', math.nan):6.2f} GiB | patched {row.get('lean_mem', math.nan):6.2f} GiB "
          f"{row.get('lean_t', math.nan):8.1f} s {row.get('lean_kind', '-')} {row.get('lean_order', '-')} "
          f"{row.get('lean_pairs', '-')} pairs | memory ratio {row.get('ratio_mem', math.nan):.3f}")
for name, data in (("summary.csv", summary), ("configs.csv", ok_all)):
    with open(f"{outdir}/{name}", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in data for k in r)), lineterminator="\n")
        w.writeheader()
        w.writerows(data)
