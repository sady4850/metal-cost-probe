#!/usr/bin/env python3
"""Summarise several full runs of one commit: for every case, the median of the runs' medians, their range, and flags.

Usage: tools/summary.py results/<machine> [--commit HASH]
Writes <dir>/summary.csv and prints the flagged cases. Runs are the subdirectories whose env.txt names the commit (the
latest commit seen, if none is given).

Flags:
  spread   the runs' medians differ by more than 5% (largest over smallest)
  loose    in most runs, the quartiles lie more than 3% apart
  clock    in some run, the case ran below 1.2 GHz
  bound    a matrix product faster than 4.0 core cycles (128 multiply-adds a cycle is the core's peak)
"""
import csv, os, re, statistics, sys

def runs_of(root, commit):
    found = []
    for d in sorted(os.listdir(root)):
        env = os.path.join(root, d, "env.txt")
        if not os.path.exists(env) or not os.path.exists(os.path.join(root, d, "results.csv")):
            continue
        m = re.search(r"^commit: (\S+)", open(env).read(), re.M)
        if m:
            found.append((m.group(1), d))
    if not found:
        sys.exit("no runs")
    commit = commit or found[-1][0]
    return commit, [d for c, d in found if c == commit]

def main():
    root = sys.argv[1]
    commit = sys.argv[sys.argv.index("--commit") + 1] if "--commit" in sys.argv else None
    commit, dirs = runs_of(root, commit)
    cases, order = {}, []
    for d in dirs:
        for row in csv.DictReader(open(os.path.join(root, d, "results.csv"))):
            key = (row["test"], row["case"])
            if key not in cases:
                cases[key] = {"unit": row["unit"], "runs": {}}
                order.append(key)
            cases[key]["runs"][d] = row
    out = os.path.join(root, "summary.csv")
    flagged = []
    with open(out, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["test", "case", "median of runs", "unit", "lowest run", "highest run", "runs", "flags"] + dirs)
        for key in order:
            c = cases[key]
            vals = {d: float(r["value"]) for d, r in c["runs"].items()}
            v = list(vals.values())
            med = statistics.median(v)
            flags = []
            lo, hi = min(v), max(v)
            if lo > 0 and hi / lo > 1.05 or lo < 0 < hi:
                flags.append("spread")
            loose = sum(1 for r in c["runs"].values() if r["p25"] and r["p75"] and float(r["value"]) != 0
                        and (float(r["p75"]) - float(r["p25"])) / abs(float(r["value"])) > 0.03)
            if loose * 2 > len(v):
                flags.append("loose")
            if any(r.get("ghz") and float(r["ghz"]) < 1.2 for r in c["runs"].values()):
                flags.append("clock")
            if key[0] in ("matrix", "matrix geometry") and lo < 4.0:
                flags.append("bound")
            w.writerow([key[0], key[1], f"{med:.5g}", c["unit"], f"{lo:.5g}", f"{hi:.5g}", len(v), " ".join(flags)] +
                       [f"{vals[d]:.5g}" if d in vals else "" for d in dirs])
            if flags:
                flagged.append((key, med, lo, hi, flags))
    print(f"commit {commit}, {len(dirs)} runs: {', '.join(dirs)}")
    print(f"{len(order)} cases, {len(flagged)} flagged; written to {out}")
    by = {}
    for key, med, lo, hi, flags in flagged:
        for fl in flags:
            by.setdefault(fl, []).append(key)
    for fl, keys in sorted(by.items()):
        tests = {}
        for t, _ in keys:
            tests[t] = tests.get(t, 0) + 1
        print(f"  {fl}: {len(keys)} cases ({', '.join(f'{t} {n}' for t, n in sorted(tests.items()))})")

main()
