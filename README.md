# Is It New, and Does It Matter? Audited Open-Set Detection and Consequence-Aware Triage of Kubernetes Falco Alerts

Code and summary results for the WARP Falco part of the paper. A Transformer encoder,
pre-trained with self-supervised contrastive learning and fine-tuned to separate benign from
malicious Falco alerts, provides a detection confidence and a class-centred Mahalanobis novelty
score. Together they assign each alert to one of three states: benign, known attack or unknown.
A label-free impact model scores each alert from its visible fields only. Confidence, novelty and
impact are combined into a ranked triage queue. The repository also contains the audit of the
public WARP Falco dataset. The audit shows that WARP attack labels name attack scenarios rather
than the rules that fired, that benign and attack alerts use different text formats, that
held-out attacks share pods with the training data, and that after canonicalisation every attack
alert's field list copies a benign alert. The scripts re-run open-set detection while removing
these artifacts one at a time (original alerts → unique-text metrics → pod-exclusive held-out sets
→ canonical format). They compare the detector with seven baselines over 6 held-out scenarios and
up to 10 seeds, and evaluate the triage rankings.

> **Note on the earlier version of this repository.** This repository was previously named
> `Contrastive-Transformer-Open-Set-Kubernetes-Detection`. That earlier version (preserved under
> the git tag [`v1-original`](../../tree/v1-original)) accompanied a previous manuscript. As
> documented in this paper, the results of that manuscript depend on dataset artifacts of
> WARP Falco. Use the tag only to inspect the original code. The current `main` branch is the
> audited release.

## Data (not redistributed)

This repository does **not** contain the WARP data or any file derived from it. Download the
release of Bagheri et al. from the authors' repository:

<https://github.com/simabagheri1/Falco-Alerts-Dataset-with-APT-attacks>
(file `WARP_Falco_Alerts_Labeled_Dataset.zip`, 22,827,924 bytes,
SHA-256 `f683c25ec69236705e798e765e978c47e0298356bcb5f9585dd0dc32ee3c8a11` for the copy used here)

```bash
mkdir -p data
unzip WARP_Falco_Alerts_Labeled_Dataset.zip -d data/
# -> data/WARP_Falco_Alerts_Labeled_Dataset/Collected_Alerts/Final Processed and Labeled Alerts/*.json
```

## Setup

Tested with Python 3.12.3 on Linux with an NVIDIA RTX 3080 (CUDA 12.8).

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
# For a specific CUDA build of torch, e.g. CUDA 12.8:
#   pip install torch==2.9.0 --index-url https://download.pytorch.org/whl/cu128
```

Without a GPU everything runs on the CPU (`--cpu`), but the grid will be much slower.

## Reproduce

All commands are run from the repository root. Outputs go to `runs/` (git-ignored). The shipped
`results/` folder holds the outputs of the run reported in the paper.

**(a) Dataset CSV** (about 10 s). Rebuilds `clean_falco_alerts.csv` from the 10 pod files of
"Final Processed and Labeled Alerts". The script drops the 5 exact duplicate records and checks
the counts: 176,644 rows, 175,257 benign and 1,387 attack.

```bash
python3 make_clean_csv.py \
    --warp-dir "data/WARP_Falco_Alerts_Labeled_Dataset/Collected_Alerts/Final Processed and Labeled Alerts" \
    --out data/clean_falco_alerts.csv
# optional: --compare <existing csv> checks that the output is identical
```

**(b) Audit findings** (about 1 min, no training). Writes `runs/audit/audit_findings.txt`, which
gives canonical copy shares per scenario, the CSV origin and the pod structure. It also builds all
120 splits as a feasibility check (`split_check.csv`). `e0_checks.py` gives the rule_name × label
and severity × label crosstabs.

```bash
python3 merged_experiments.py --csv data/clean_falco_alerts.csv --out runs/audit --check-splits
python3 e0_checks.py --csv data/clean_falco_alerts.csv > runs/e0_report.txt
```

**(c) Full grid, 120 runs, Tables 3–5** (about **134 min** on an RTX 3080). The 120 runs are
P1_canon × 6 scenarios × 10 seeds, plus P1_orig and P1_podex × 6 scenarios × 5 seeds. The
no-SSL ablation trains on seeds 0–4 of P1_canon. Results are appended after every run, and a
restarted run skips finished runs.

```bash
nohup python3 merged_experiments.py --csv data/clean_falco_alerts.csv --out runs/grid > runs/grid.log 2>&1 &
# rebuild tables.tex from finished CSVs only:
python3 merged_experiments.py --out runs/grid --aggregate-only
```

**(d) Follow-up decomposed analysis** (about **70 min** on an RTX 3080). This re-runs P1_canon
(60 runs) with per-alert score dumps. It then runs `followup_analysis.py`, which writes
`runs/followup.txt` with: AUROC of held-out attacks vs known attacks / known benign / all, the
three-state decision, triage including unseen recall among attacks, the severity leak check and
TF-IDF nearest-neighbour distances. Section 0 of that file compares the re-run with
`results/detection.csv`.

```bash
nohup python3 merged_experiments.py --csv data/clean_falco_alerts.csv --protocols P1_canon \
    --dump-scores --out runs/followup_run --followup-out runs/followup.txt \
    --reference-dir results > runs/followup_run.log 2>&1 &
# analysis only, from existing dumps:
python3 followup_analysis.py --run-dir runs/followup_run --out runs/followup.txt --reference-dir results
```

**Quick check** (about 1.5 min). Runs one scenario and one seed. Its AUROCs match the
corresponding rows of `results/detection.csv` exactly.

```bash
python3 merged_experiments.py --csv data/clean_falco_alerts.csv --out runs/smoke \
    --protocols P1_canon --holdouts "Contact K8S API Server From Container" --seeds 0
```

## Paper element → output file

| Paper element | Output (in `results/`, or `runs/...` after a re-run) |
|---|---|
| Section 4.1, audit of WARP (artifacts A1–A4, CSV origin, missing pod) | `audit_findings.txt` (step b); `e0_report.txt` (step b) |
| Section 4.1, dataset counts (176,644 / 175,257 / 1,387) | output of `make_clean_csv.py` (step a) |
| Table 2, impact indicators | implemented in `merged_experiments.py` (`RULE_LEVEL`, `impact_score`) |
| Table 3, RQ1 AUROC as artifacts are removed | `tables.tex` block "Table 3"; raw values in `detection.csv` (P1_orig, P1_podex, P1_canon) |
| Table 4, RQ2 detection, WARP columns | `tables.tex` block "Table 4"; `detection.csv` (P1_canon, level `unique`) |
| Table 5, RQ3 triage at K=25 (WARP values) | `tables.tex` triage comment lines; `triage.csv`; `followup.txt` item 3 |
| Table 6, "Ours" WARP row and the abstract AUROC | `tables.tex` block "Table 6" |
| Section 5.2 text: SSL and covariance ablations, Wilcoxon/Holm tests | `tables.tex` comment lines |
| Section 5.2 text: three-state confusion at q = 0.95 / 0.99 | `threestate.csv`; `tables.tex`; `followup.txt` item 2 |
| Split sizes (alerts and pods per partition, every run) | `partitions.csv` |
| Follow-up: AUROC by comparison set, severity leak, TF-IDF NN check | `followup.txt` items 1, 4, 5 |

The testbed columns of Tables 4 and 5, Fig. 2 (critical recall vs K) and the testbed rows of
Table 6 come from the testbed dataset. They are not produced by this repository.

## Files

| File | Purpose |
|---|---|
| `make_clean_csv.py` | WARP release → `clean_falco_alerts.csv`, with count checks |
| `merged_experiments.py` | parsing, canonical format, pod-exclusive splits, model, baselines, three-state, triage, aggregation, audit findings |
| `k8s_falco_contrastive_ood_v2.py` | shared components imported by the above: sanitiser, tokenizer, vocabulary, Transformer, NT-Xent, pooled Mahalanobis, metrics |
| `followup_analysis.py` | follow-up analysis from per-alert score dumps |
| `e0_checks.py` | label, rule_name and severity crosstabs |
| `results/` | summary outputs of the reported run (no per-alert scores, no model weights) |

## Citation

```bibtex
@inproceedings{ali2026isitnew,
  title     = {Is It New, and Does It Matter? Audited Open-Set Detection and
               Consequence-Aware Triage of Kubernetes Falco Alerts},
  author    = {Ali, Syed Waqas and others},
  booktitle = {to appear},
  year      = {2026},
  note      = {to appear}
}
```

## License

MIT, see `LICENSE`. The WARP Falco dataset is subject to the terms of its authors.
