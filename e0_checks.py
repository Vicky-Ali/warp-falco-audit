#!/usr/bin/env python3
"""
e0_checks.py -- label and severity checks on clean_falco_alerts.csv (no torch needed).

1. rule_name x label crosstab, unique texts per rule_name x label, severity x label: do benign
   rows carry the same rule names as the critical-impact attack scenarios, and is the Falco
   severity separated by label?
2. How the impact score of the earlier risk-prioritisation scripts was assigned: prints every
   line of those scripts that mentions impact and flags lines that also use the label or
   rule_name. Those scripts are not part of this release; pass their folder with --dir
   (missing scripts are reported and skipped).
3. Which script in --dir wrote the earlier triage tables.

  python3 e0_checks.py --csv data/clean_falco_alerts.csv > runs/e0_report.txt
"""
import argparse
import re
from pathlib import Path

import pandas as pd

CRITICAL = ["Launch Privileged Container", "Launch Sensitive Mount Container"]
SCRIPTS = ["k8s_falco_final_experiment.py", "k8s_falco_risk_prioritization_v1.py",
           "k8s_falco_risk_prioritization_v2.py", "k8s_falco_risk_prioritization_v2_1.py"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="data/clean_falco_alerts.csv")
    ap.add_argument("--dir", default=".", help="folder with the earlier risk-prioritisation scripts")
    a = ap.parse_args()

    d = pd.read_csv(a.csv, low_memory=False)
    pd.set_option("display.width", 200, "display.max_rows", 500)
    print("=" * 70, "\n1. rule_name x label (events)")
    print(pd.crosstab(d["rule_name"], d["label"], margins=True).to_string())
    print("\nunique alert texts per rule_name x label")
    print(d.groupby(["rule_name", "label"])["alert_text"].nunique().unstack(fill_value=0).to_string())
    print("\nseverity x label")
    print(pd.crosstab(d["severity"], d["label"]).to_string())
    for r in CRITICAL:
        sub = d[d["rule_name"] == r]
        print("\n[%s] events by label: %s" % (r, sub["label"].value_counts().to_dict()))

    print("=" * 70, "\n2. impact assignment in risk scripts")
    for s in SCRIPTS:
        p = Path(a.dir) / s
        if not p.exists():
            print("  (missing) %s" % s)
            continue
        lines = p.read_text(errors="ignore").splitlines()
        print("\n--- %s (%d lines)" % (s, len(lines)))
        for i, ln in enumerate(lines, 1):
            if re.search(r"impact|IMPACT|taxonomy|severity_map|rule_to", ln):
                flag = ""
                if re.search(r"label|_y\b|y_true|is_true_unseen|is_ood", ln):
                    flag += "  <-- USES LABEL?"
                if re.search(r"rule_name|rule_col", ln):
                    flag += "  <-- USES rule_name"
                print("%5d: %s%s" % (i, ln.rstrip()[:150], flag))

    print("=" * 70, "\n3. which script writes Paper B's outputs")
    for p in sorted(Path(a.dir).glob("*.py")):
        t = p.read_text(errors="ignore")
        if re.search(r"proposed_vs_falco_severity|falco_severity|unseen_precision|enrichment", t):
            print("  ", p.name)


if __name__ == "__main__":
    main()
