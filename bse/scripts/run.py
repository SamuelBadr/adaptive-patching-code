"""Run BSE contractions given by their labels (the labels of results/runs.csv), one after another:

    r<rtol>_ib<start bond>_mono[_bt<n>][_rep<tag>]                    monolith
    r<rtol>_ib<start bond>_f<frac>_<omega|cycle>[_bt<n>][_rep<tag>]   patched, cap = frac × the bond dimension at rtol
                                                                      (data/bonds.csv), split along ω or ω and ν/ν'
_bt<n>: bubble tolerance 1e-<n> (default 1e-10). _rep<tag> only marks a repeat, except _repprof, which also records
the resident memory of the process every 2 ms (OUT/traces/<label>.csv, Fig. 17(d)).
Each run appends a row to OUT/runs.csv and writes its log to OUT/logs/<label>.log.
    [THREADS=12] [OUT=out] python3 scripts/run.py LABEL [LABEL ...]        (from bse/, after cargo build --release)
"""
import csv
import math
import os
import re
import subprocess
import sys
import threading
import time

LABEL = re.compile(r"^r(?P<rtol>[0-9.e-]+)_ib(?P<ib>\d+)_(?:mono|f(?P<frac>[0-9.]+)_(?P<split>omega|cycle))"
                   r"(?:_bt(?P<bt>\d+))?(?:_rep(?P<rep>\w+))?$")
out = os.environ.get("OUT", "out")
threads = os.environ.get("THREADS", "12")
cpu = next((l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")), "unknown CPU")
cpu = re.sub(r" \d+-Core Processor$", "", cpu)
machine = f"{cpu} ({threads} threads)"


def bonds(rtol):
    """Bond dimensions of Gamma and F compressed at relative tolerance rtol (data/bonds.csv)."""
    rows = list(csv.DictReader(open("data/bonds.csv")))
    r = next(r for r in rows if math.isclose(float(r["rtol"]), rtol))
    return int(r["Gamma"]), int(r["F"])


def trace(proc, samples):
    while proc.poll() is None:
        try:
            with open(f"/proc/{proc.pid}/status") as f:
                rss = next(int(l.split()[1]) for l in f if l.startswith("VmRSS:"))
            samples.append((time.time(), rss))
        except (OSError, StopIteration):
            break
        time.sleep(0.002)


for label in sys.argv[1:]:
    m = LABEL.match(label)
    if not m:
        sys.exit(f"{label}: not a run label")
    rtol = float(m["rtol"])
    args = ["./target/release/bse", "--dir", "data", "--csv", f"{out}/runs.csv", "--label", label, "--machine", machine,
            "--rtol", m["rtol"], "--initial-max-bond", m["ib"], "--bubble-tol", f"1e-{m['bt'] or 10}"]
    if m["frac"]:
        caps = [max(2, round(float(m["frac"]) * b)) for b in bonds(rtol)]
        args += ["--cap", str(caps[0]), "--cap-right", str(caps[1]), "--split", m["split"]]
    os.makedirs(f"{out}/logs", exist_ok=True)
    env = dict(os.environ, RAYON_NUM_THREADS=threads, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    print(f"{time.strftime('%T')} {label}: {' '.join(args[1:])}", flush=True)
    with open(f"{out}/logs/{label}.log", "w") as log:
        proc = subprocess.Popen(args, stdout=log, stderr=subprocess.STDOUT, env=env)
        samples = []
        if m["rep"] == "prof":
            sampler = threading.Thread(target=trace, args=(proc, samples))
            sampler.start()
            sampler.join()
        proc.wait()
    if samples:
        os.makedirs(f"{out}/traces", exist_ok=True)
        with open(f"{out}/traces/{label}.csv", "w") as f:
            f.write("t,rss_kib\n")
            f.writelines(f"{t - samples[0][0]:.4f},{r}\n" for t, r in samples)
    print(f"{time.strftime('%T')} {label}: exit {proc.returncode}", flush=True)
    if proc.returncode:
        sys.exit(proc.returncode)
