#!/usr/bin/env python3
"""T1.9 — per-phase time of every workload, from run_ip1.py results.

No new measurement: every frame line of both hosts already carries its
phases, and run_ip1.py keeps their medians in results.json:

  RISC-V (scalar, packet)   vertex, clear, setup, raster  (sum ~ wall)
  Vulkan (vulkan, ...-rb)   record, submit, wait, readback (sum ~ host)

For each workload and mode this prints the phase medians in ms and the share
of the frame, and names the dominant phase. A RISC-V frame is dominated by
raster (the fragment shader runs inside it) unless the geometry is heavy, in
which case setup (triangle setup + binning, not vectorised) takes over.

  Usage: python3 test/bench/ip1/t1_9_phases.py RESULTS.json [...]
             [--modes scalar packet vulkan] [--csv out.csv]
"""

import argparse
import csv
import json
from pathlib import Path

PHASES = {
    "rv": ("wall", ["vertex", "clear", "setup", "raster"]),
    "vk": ("host", ["record", "submit", "wait", "readback"]),
}


def family(mode):
    return "rv" if mode in ("scalar", "packet") else "vk"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results", nargs="+", type=Path)
    ap.add_argument("--modes", nargs="+", default=None)
    ap.add_argument("--csv", type=Path)
    a = ap.parse_args()

    rows = []
    for rp in a.results:
        workloads = json.loads(rp.read_text())["workloads"]
        for key, w in workloads.items():
            summary = w.get("summary_unthrottled") or w.get("summary") or {}
            for mode, s in summary.items():
                if a.modes and mode not in a.modes:
                    continue
                total_key, phases = PHASES[family(mode)]
                if total_key not in s:
                    continue
                total = s[total_key]["median_ms"]
                vals = {p: s[p]["median_ms"] for p in phases if p in s}
                dom = max(vals, key=vals.get) if vals else ""
                rows.append({"results": rp.as_posix(), "workload": key, "test": w.get("test"), "mode": mode,
                             "total_ms": total, **{f"{p}_ms": vals.get(p) for p in phases},
                             **{f"{p}_pct": 100 * vals[p] / total if total and p in vals else None for p in phases},
                             "dominant": dom})

    for fam, (total_key, phases) in PHASES.items():
        sel = [r for r in rows if family(r["mode"]) == fam]
        if not sel:
            continue
        print(f"\n| workload | mode | {total_key} ms | " + " | ".join(phases) + " | dominant |")
        print("|---|---|---:|" + "---:|" * len(phases) + "---|")
        for r in sel:
            cells = [f"{r[p + '_ms']:.3f} ({r[p + '_pct']:.0f} %)" if r[p + "_ms"] is not None else "-" for p in phases]
            print(f"| {r['workload']} | {r['mode']} | {r['total_ms']:.3f} | " + " | ".join(cells) + f" | {r['dominant']} |")

    if a.csv:
        with a.csv.open("w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=sorted({k for r in rows for k in r}, key=lambda k: list(rows[0]).index(k)
                                                      if k in rows[0] else 99))
            wr.writeheader()
            wr.writerows(rows)


if __name__ == "__main__":
    main()
