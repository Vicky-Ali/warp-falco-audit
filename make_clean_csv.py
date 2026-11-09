#!/usr/bin/env python3
"""
make_clean_csv.py -- rebuild clean_falco_alerts.csv from the WARP Falco release.

Input : the folder "Collected_Alerts/Final Processed and Labeled Alerts" of the WARP release
        (10 files Alerts-Pod-<id>.json, 176,649 records).
Output: clean_falco_alerts.csv with columns timestamp, rule_name, severity, alert_text, label
        (176,644 rows: 175,257 benign, 1,387 attack).

Steps: read the 10 pod files in the fixed order below (the order of the CSV used in the paper;
row order matters because splits are drawn over row indices), keep the fields
time -> timestamp, rule -> rule_name, priority -> severity, output -> alert_text, label -> label,
and drop the 5 exact duplicate records (4 normal, 1 attack), keeping the first occurrence.

  python3 make_clean_csv.py \
      --warp-dir "data/WARP_Falco_Alerts_Labeled_Dataset/Collected_Alerts/Final Processed and Labeled Alerts" \
      --out data/clean_falco_alerts.csv [--compare path/to/existing.csv]
"""
import argparse
import json
from pathlib import Path

import pandas as pd

POD_ORDER = ["bqwtm", "jdbjh", "4xs77", "tcr4q", "qk6b5", "cq4cs", "sxchm", "j2xzj", "544xc", "vh42r"]
EXPECTED = dict(records=176_649, duplicates=5, rows=176_644, benign=175_257, attack=1_387)
COLUMNS = {"time": "timestamp", "rule": "rule_name", "priority": "severity", "output": "alert_text", "label": "label"}


def build(warp_dir):
    warp_dir = Path(warp_dir)
    found = sorted(p.name for p in warp_dir.glob("Alerts-Pod-*.json"))
    expected = sorted(f"Alerts-Pod-{p}.json" for p in POD_ORDER)
    if found != expected:
        raise SystemExit(f"unexpected pod files in {warp_dir}:\n  found    {found}\n  expected {expected}")
    frames = []
    for pod in POD_ORDER:
        recs = json.loads((warp_dir / f"Alerts-Pod-{pod}.json").read_text())
        frames.append(pd.DataFrame(recs)[list(COLUMNS)])
    raw = pd.concat(frames, ignore_index=True)
    dup = raw.duplicated(keep="first")
    d = raw[~dup].rename(columns=COLUMNS).reset_index(drop=True)
    d["timestamp"] = pd.to_datetime(d["timestamp"], utc=True).astype(str)
    d = d[["timestamp", "rule_name", "severity", "alert_text", "label"]]

    counts = dict(records=len(raw), duplicates=int(dup.sum()), rows=len(d),
                  benign=int((d["label"] == "normal").sum()), attack=int((d["label"] == "attack").sum()))
    print("records {records:,} | exact duplicates dropped {duplicates} | rows {rows:,} | "
          "benign {benign:,} | attack {attack:,}".format(**counts))
    print("duplicates by label:", raw[dup]["label"].value_counts().to_dict())
    bad = {k: (v, EXPECTED[k]) for k, v in counts.items() if v != EXPECTED[k]}
    if bad:
        raise SystemExit(f"count check FAILED (got, expected): {bad}")
    print("count check OK")
    return d


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--warp-dir", required=True,
                    help='path to "Collected_Alerts/Final Processed and Labeled Alerts" of the WARP release')
    ap.add_argument("--out", default="data/clean_falco_alerts.csv")
    ap.add_argument("--compare", default=None, help="existing CSV that the output must equal")
    a = ap.parse_args()

    d = build(a.warp_dir)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    d.to_csv(out, index=False)
    print(f"wrote {out}")
    if a.compare:
        same_bytes = Path(a.compare).read_bytes() == out.read_bytes()
        ref = pd.read_csv(a.compare, low_memory=False)
        new = pd.read_csv(out, low_memory=False)
        same_frame = ref.equals(new)
        print(f"compare with {a.compare}: identical bytes={same_bytes}, identical table={same_frame}")
        if not same_frame:
            raise SystemExit("output differs from the reference CSV")


if __name__ == "__main__":
    main()
