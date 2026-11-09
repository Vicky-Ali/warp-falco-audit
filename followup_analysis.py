#!/usr/bin/env python3
"""
followup_analysis.py -- decomposed follow-up analysis of the WARP grid, computed from the per-alert
score dumps that `merged_experiments.py --dump-scores` writes to <run dir>/scores/.  No training.

  1. open-set AUROC by comparison set (held-out vs known attacks / known benign / all)
  2. three-state decision at q = 0.95
  3. triage at K = 10, 25, 50, 100, incl. unseen recall among attack alerts only
  4. Falco severity leak check
  5. TF-IDF nearest-neighbour distances

  python3 followup_analysis.py --run-dir runs/followup_run --out runs/followup.txt --reference-dir results
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.metrics import roc_auc_score

METHODS = ["template", "tfidf_nn", "iforest", "msp", "energy", "deep_knn", "ours_no_ssl", "ours"]
SHORT = {"template": "template", "tfidf_nn": "tfidf_nn", "iforest": "iforest", "msp": "msp", "energy": "energy",
         "deep_knn": "deep_knn", "ours_no_ssl": "ours_noSSL", "ours": "ours"}
KS = [10, 25, 50, 100]
N_PERM = 100
COMBOS = {"C": "C", "N": "N", "I": "I", "C+N": "CN", "C+I": "CI", "N+I": "NI", "C+N+I": "CNI"}


def holm(pvals):
    p = np.asarray(pvals, float)
    order, adj, run = np.argsort(p), np.empty(len(p)), 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (len(p) - r) * p[i]))
        adj[i] = run
    return adj


def auc(y, s):
    y = np.asarray(y)
    return roc_auc_score(y, s) if 0 < y.sum() < len(y) else np.nan


def msd(x, nd=3):
    x = pd.Series(x, dtype=float).dropna()
    if len(x) == 0:
        return "--"
    sd = x.std(ddof=1) if len(x) > 1 else 0.0
    return f"{x.mean():.{nd}f} +- {sd:.{nd}f}"


def tag_of(protocol, h, seed):
    return re.sub(r"[^A-Za-z0-9]+", "_", f"{protocol}__{h}__seed{seed}")


def eval_ranking(keys, att, ho, crit, rng, Ks=KS, n_perm=N_PERM):
    """keys: primary first, descending; random tie-break per permutation (as merged_experiments).
    -> {K: [attack P@K, attack R@K, unseen R@K, nDCG@K, #critical in top K]} averaged over perms."""
    n, n_att, n_ho = len(att), att.sum(), ho.sum()
    Kmax = max(Ks)
    disc = 1.0 / np.log2(np.arange(2, Kmax + 2))
    prim = np.asarray(keys[0], float)
    if n > Kmax:
        thr = np.partition(prim, n - Kmax)[n - Kmax]
        cand = np.where(prim >= thr)[0]
    else:
        cand = np.arange(n)
    keys_c = [np.asarray(k, float)[cand] for k in keys]
    acc = {K: np.zeros(5) for K in Ks}
    for _ in range(n_perm):
        r = rng.random(len(cand))
        order = cand[np.lexsort([r] + [-k for k in reversed(keys_c)])[:Kmax]]
        a, h, c = att[order], ho[order], crit[order]
        for K in Ks:
            kk = min(K, n)
            idcg = disc[:min(K, int(n_att))].sum()
            acc[K] += [a[:kk].mean(), a[:kk].sum() / max(n_att, 1), h[:kk].sum() / max(n_ho, 1),
                       (a[:kk] * disc[:kk]).sum() / idcg if idcg > 0 else np.nan, c[:kk].sum()]
    return {K: acc[K] / n_perm for K in Ks}


def load_runs(run_dir, protocol):
    runs = pd.read_csv(run_dir / "runs.csv")
    runs = runs[runs.protocol == protocol].sort_values(["holdout", "seed"])
    out = []
    for _, r in runs.iterrows():
        t = tag_of(protocol, r.holdout, int(r.seed))
        f = run_dir / "scores" / f"{t}.csv.gz"
        if not f.exists():
            print(f"[WARN] no score dump for {t}; skipped")
            continue
        df = pd.read_csv(f)
        meta = json.loads((run_dir / "scores" / f"{t}.json").read_text())
        out.append((r.holdout, int(r.seed), df, meta))
    return out


def run(run_dir, out_file, ref_dir=None, protocol="P1_canon"):
    run_dir, out_file = Path(run_dir), Path(out_file)
    data = load_runs(run_dir, protocol)
    if not data:
        raise SystemExit(f"no score dumps in {run_dir}/scores")
    L = []
    P = L.append
    P(f"WARP follow-up analysis ({protocol}), from per-alert score dumps in {run_dir}/scores")
    P(f"runs: {len(data)} (scenario, seed) pairs; scenarios: {sorted({h for h, *_ in data})}")
    P("mean +- s.d. over (scenario, seed) pairs unless stated. ho = held-out attacks, katt = known-test")
    P("attacks, kben = known-test benign. 'unique' = one row per unique model-input text.")
    P("")

    # ------------------------------------------------------------------ reproducibility
    det_new = pd.read_csv(run_dir / "detection.csv")
    det_new = det_new[det_new.protocol == protocol]
    if ref_dir is not None and (Path(ref_dir) / "detection.csv").exists():
        ref = pd.read_csv(Path(ref_dir) / "detection.csv")
        ref = ref[ref.protocol == protocol]
        mg = det_new.merge(ref, on=["protocol", "holdout", "seed", "method", "level"], suffixes=("_new", "_ref"))
        P("0. Re-run vs finished grid (AUROC, ho vs all known-test = Table 4 definition)")
        P(f"   {'method':<16}{'level':<8}{'n':>4}{'re-run':>18}{'finished':>18}{'max|diff|':>11}")
        for (m, lv), g in mg.groupby(["method", "level"]):
            P(f"   {m:<16}{lv:<8}{len(g):>4}{msd(g.auroc_new):>18}{msd(g.auroc_ref):>18}"
              f"{(g.auroc_new - g.auroc_ref).abs().max():>11.4f}")
        P("")

    # ------------------------------------------------------------------ item 1
    rows, mixed = [], []
    for h, s, df, meta in data:
        df["ho"] = (df.part == 3).astype(int)
        cols = [m for m in METHODS if f"s_{m}" in df]
        g = df.groupby("text_id", sort=False)
        u = g[[f"s_{m}" for m in cols]].max()
        u["ho"] = g.ho.max()
        u["att"] = g.y.max()
        u["ben"] = g.y.apply(lambda v: int((v == 0).any()))
        u["cat"] = np.where(u.ho == 1, "ho", np.where(u.att == 1, "katt", "kben"))
        mixed.append(dict(ho_with_known=int(((g.ho.min() == 0) & (u.ho == 1)).sum()),
                          att_and_ben=int(((u.att == 1) & (u.ben == 1)).sum()),
                          n_ho=int((u.cat == "ho").sum()), n_katt=int((u.cat == "katt").sum()),
                          n_kben=int((u.cat == "kben").sum())))
        for m in cols:
            sc = u[f"s_{m}"].to_numpy()
            cat = u.cat.to_numpy()
            r = {"holdout": h, "seed": s, "method": m}
            for name, other in (("a", ["katt"]), ("b", ["kben"]), ("c", ["katt", "kben"])):
                sel = (cat == "ho") | np.isin(cat, other)
                r[name] = auc(cat[sel] == "ho", sc[sel])
            rows.append(r)
    A1 = pd.DataFrame(rows)
    mx = pd.DataFrame(mixed)
    P("1. Open-set AUROC by comparison set (unique alerts)")
    P(f"   unique texts per run: ho {msd(mx.n_ho, 1)}, katt {msd(mx.n_katt, 1)}, kben {msd(mx.n_kben, 1)}")
    P(f"   texts shared by a held-out and a known-test alert: total {mx.ho_with_known.sum()} over all runs "
      f"(counted as ho); texts with both a known attack and a benign alert: {mx.att_and_ben.sum()} (counted as katt)")
    P(f"   {'method':<12}{'n':>4}{'(a) ho vs katt':>18}{'(b) ho vs kben':>18}{'(c) ho vs all':>18}")
    for m in METHODS:
        g = A1[A1.method == m]
        if len(g):
            P(f"   {SHORT[m]:<12}{len(g):>4}{msd(g.a):>18}{msd(g.b):>18}{msd(g.c):>18}")
    P("")
    P("   (a) ho vs katt per scenario (n = seeds)")
    sc_list = sorted(A1.holdout.unique(), key=lambda x: -sum(1 for h, *_ in data if h == x))
    P(f"   {'scenario':<40}{'n':>3}" + "".join(f"{SHORT[m]:>16}" for m in ("ours", "deep_knn", "template")))
    for h in sc_list:
        g = A1[A1.holdout == h]
        P(f"   {h[:39]:<40}{g.seed.nunique():>3}" +
          "".join(f"{msd(g[g.method == m].a):>16}" for m in ("ours", "deep_knn", "template")))
    P("")
    P("   Paired Wilcoxon on (a), ours vs baseline over (scenario, seed) pairs, Holm over 7 comparisons")
    piv = A1.pivot_table(index=["holdout", "seed"], columns="method", values="a")
    st = []
    for m in METHODS[:-1]:
        if m not in piv:
            continue
        pr = piv[["ours", m]].dropna()
        dlt = pr["ours"] - pr[m]
        if (dlt != 0).any():
            W, p = wilcoxon(pr["ours"], pr[m])
        else:
            W, p = 0.0, 1.0
        st.append(dict(m=m, n=len(pr), diff=dlt.mean(), W=W, p=p))
    st = pd.DataFrame(st)
    st["p_holm"] = holm(st.p)
    P(f"   {'comparison':<24}{'n':>4}{'mean diff':>11}{'W':>9}{'p':>11}{'p_holm':>11}")
    for _, r in st.iterrows():
        P(f"   {'ours vs ' + SHORT[r.m]:<24}{r.n:>4}{r['diff']:>+11.3f}{r.W:>9.1f}{r.p:>11.2e}{r.p_holm:>11.2e}")
    P("")

    # ------------------------------------------------------------------ item 2
    P("2. Three-state decision at q=0.95 (theta = 0.95-quantile of validation novelty)")
    P("   rule: unknown if N > theta, else known attack if C >= 0.5, else benign")
    tsr = []
    for h, s, df, meta in data:
        th = meta["theta"]["0.95"]
        state = np.where(df.part == 3, 2, df.y)
        pred = np.where(df.s_ours > th, 2, (df.C >= 0.5).astype(int))
        tmp = pd.DataFrame({"t": state, "p": pred, "text_id": df.text_id})
        uu = tmp.groupby("text_id", sort=False).agg(t=("t", "max"), p=("p", "first"))
        for level, (tt, pp) in (("unique", (uu.t.to_numpy(), uu.p.to_numpy())), ("event", (state, pred))):
            for tn, ti in (("ho", 2), ("katt", 1), ("kben", 0)):
                sel = tt == ti
                tsr.append(dict(level=level, true=tn, n=int(sel.sum()),
                                unknown=(pp[sel] == 2).sum(), known=(pp[sel] == 1).sum(), benign=(pp[sel] == 0).sum()))
    T = pd.DataFrame(tsr)
    for level in ("unique", "event"):
        P(f"   [{level}]  {'true class':<12}{'n/run':>10}{'-> unknown':>18}{'-> known attack':>18}{'-> benign':>18}"
          f"   pooled shares unk/known/ben")
        for tn in ("ho", "katt", "kben"):
            g = T[(T.level == level) & (T.true == tn)]
            sh = g[["unknown", "known", "benign"]].div(g.n.replace(0, np.nan), axis=0)
            tot = g[["unknown", "known", "benign"]].sum() / g.n.sum()
            P(f"   {'':<10}{tn:<12}{g.n.mean():>10.1f}{msd(sh.unknown):>18}{msd(sh.known):>18}{msd(sh.benign):>18}"
              f"   {tot.unknown:.3f}/{tot.known:.3f}/{tot.benign:.3f}")
    P("")

    # ------------------------------------------------------------------ items 3 + 4
    tri, crit_rows = [], []
    for h, s, df, meta in data:
        rng = np.random.default_rng(s)
        att = df.y.to_numpy(float)
        ho = (df.part == 3).to_numpy(float)
        crit = (df.sev == "Critical").to_numpy(float)
        pr = df.priority.to_numpy(float)
        ts = df.ts.to_numpy(float)
        sig = {"C": df.C.to_numpy(), "N": df.Nhat.to_numpy(), "I": df.impact.to_numpy()}
        w = meta["best_w"]
        rk = {"random": [np.zeros(len(df))], "falco_priority": [pr, ts], "falco_priority_randtie": [pr]}
        for name, c in COMBOS.items():
            rk[name] = [sum(sig[ch] for ch in c) / len(c)]
        rk["C+N+I_valtuned"] = [w[0] * sig["C"] + w[1] * sig["N"] + w[2] * sig["I"]]
        ai = att == 1
        for name, keys in rk.items():
            full = eval_ranking(keys, att, ho, crit, rng)
            sub = eval_ranking([k[ai] for k in keys], att[ai], ho[ai], crit[ai], rng)
            for K in KS:
                tri.append(dict(holdout=h, seed=s, ranking=name, K=K, P=full[K][0], attR=full[K][1],
                                unseenR=full[K][2], nDCG=full[K][3], ncrit=full[K][4], unseenR_att=sub[K][2]))
        crit_rows.append(dict(holdout=h, seed=s, crit_test=int(crit.sum()), crit_ho=int((crit * ho).sum()),
                              crit_att=int((crit * att).sum()), att_test=int(att.sum()), n_test=len(df),
                              auc_priority=auc(att, pr)))
    TR = pd.DataFrame(tri)
    P("3. Triage, event level (all rankings recomputed from the dumps, 100 random tie-break permutations)")
    P("   P@K = attack precision@K, attR@K = attack recall@K, unsR@K = unseen recall@K over all alerts,")
    P("   unsR_att@K = unseen recall@K when ONLY attack alerts are ranked, nDCG@K (attack = 1).")
    P("   falco_priority = severity then recency; falco_priority_randtie = severity, ties at random.")
    order = ["random", "falco_priority", "falco_priority_randtie", "C", "N", "I", "C+N", "C+I", "N+I", "C+N+I",
             "C+N+I_valtuned"]
    for K in KS:
        P(f"   K={K}")
        P(f"   {'ranking':<24}{'P@K':>16}{'attR@K':>16}{'unsR@K':>16}{'unsR_att@K':>16}{'nDCG@K':>16}")
        for name in order:
            g = TR[(TR.ranking == name) & (TR.K == K)]
            P(f"   {name:<24}{msd(g.P):>16}{msd(g.attR):>16}{msd(g.unseenR):>16}{msd(g.unseenR_att):>16}{msd(g.nDCG):>16}")
    P("")

    CR = pd.DataFrame(crit_rows)
    P("4. Severity leak check (Falco 'Critical' only on attacks, 'Notice'/'Debug' only on benign; e0_report.txt)")
    P(f"   test set per run: {msd(CR.n_test, 0)} alerts, {msd(CR.att_test, 1)} attacks, "
      f"{msd(CR.crit_test, 1)} Critical (of which held-out {msd(CR.crit_ho, 1)}); "
      f"Critical alerts that are attacks: {CR.crit_att.sum()}/{CR.crit_test.sum()}")
    P(f"   AUROC of the Falco priority alone as attack-vs-benign score (test set): {msd(CR.auc_priority)}")
    for name in ("falco_priority", "falco_priority_randtie"):
        g = TR[(TR.ranking == name) & (TR.K == 25)]
        P(f"   {name:<24} #Critical in top-25: {msd(g.ncrit, 2)}  (share {g.ncrit.mean() / 25:.3f}); "
          f"attack P@25 {msd(g.P)}; unseen R@25 {msd(g.unseenR)}; nDCG@25 {msd(g.nDCG)}")
    P("   #Critical in top-25 per scenario (severity then recency / random ties):")
    for h in sc_list:
        a_ = TR[(TR.ranking == "falco_priority") & (TR.K == 25) & (TR.holdout == h)].ncrit.mean()
        b_ = TR[(TR.ranking == "falco_priority_randtie") & (TR.K == 25) & (TR.holdout == h)].ncrit.mean()
        c_ = CR[CR.holdout == h].crit_test.mean()
        P(f"     {h[:39]:<40} {a_:6.2f} / {b_:6.2f}   (Critical in test set: {c_:.1f})")
    P("   falco_priority with random severity ties, all K: see item 3 rows 'falco_priority_randtie'.")
    P("")

    # ------------------------------------------------------------------ item 5
    P("5. TF-IDF nearest neighbour: distance = 1 - max cosine similarity to any TRAIN text (higher = more novel)")
    nn = []
    for h, s, df, meta in data:
        df["ho"] = (df.part == 3).astype(int)
        cat = np.where(df.ho == 1, "ho", np.where(df.y == 1, "katt", "kben"))
        dist = df.s_tfidf_nn.to_numpy()
        chk = np.abs(dist - (1 - df.tfidf_nn_sim.to_numpy())).max()
        u = pd.DataFrame({"t": df.text_id, "c": cat, "d": dist, "na": df.tfidf_nn_att}).groupby("t", sort=False).agg(
            c=("c", "first"), d=("d", "first"), na=("na", "first"))
        u.loc[df.groupby("text_id", sort=False).ho.max().to_numpy() == 1, "c"] = "ho"
        r = dict(holdout=h, seed=s, chk=chk, auc_c=auc(df.ho, dist))
        for level, (cc, dd, na) in (("event", (cat, dist, df.tfidf_nn_att.to_numpy())),
                                     ("unique", (u.c.to_numpy(), u.d.to_numpy(), u.na.to_numpy()))):
            for k in ("ho", "katt", "kben"):
                sel = cc == k
                r[f"{level}_{k}_mean"] = dd[sel].mean()
                r[f"{level}_{k}_zero"] = (dd[sel] < 1e-9).mean()
                r[f"{level}_{k}_nnatt"] = (na[sel] > 0.5).mean()
        nn.append(r)
    NN = pd.DataFrame(nn)
    P(f"   consistency: max |stored score - (1 - recomputed NN similarity)| = {NN.chk.max():.2e}")
    P(f"   event AUROC (ho vs all known-test), recomputed: {msd(NN.auc_c)}; with the sign flipped: {msd(1 - NN.auc_c)}")
    for level in ("unique", "event"):
        P(f"   [{level}] {'class':<6}{'mean NN distance':>20}{'share dist=0 (exact copy)':>28}{'share NN is attack':>22}")
        for k in ("ho", "katt", "kben"):
            P(f"   {'':<9}{k:<6}{msd(NN[f'{level}_{k}_mean'], 4):>20}{msd(NN[f'{level}_{k}_zero']):>28}"
              f"{msd(NN[f'{level}_{k}_nnatt']):>22}")
    P("   per scenario, unique: mean NN distance ho / katt / kben")
    for h in sc_list:
        g = NN[NN.holdout == h]
        P(f"     {h[:39]:<40} {g.unique_ho_mean.mean():.4f} / {g.unique_katt_mean.mean():.4f} / "
          f"{g.unique_kben_mean.mean():.4f}")
    tf = A1[A1.method == "tfidf_nn"]
    ho_m, kb_m, ka_m = (NN[f"unique_{k}_mean"].mean() for k in ("ho", "kben", "katt"))
    P(f"   sign check: score = 1 - NN cosine (max diff {NN.chk.max():.1e}), AUROC uses higher = more novel.")
    P(f"   unique AUROC tfidf_nn: (a) vs katt {msd(tf.a)}, (b) vs kben {msd(tf.b)}, (c) vs all {msd(tf.c)}")
    P(f"   unique mean NN distance: ho {ho_m:.4f} vs kben {kb_m:.4f} -> held-out attacks are "
      f"{'CLOSER to' if ho_m < kb_m else 'FARTHER from'} training text than known-test benign alerts; "
      f"vs katt {ka_m:.4f} -> {'closer' if ho_m < ka_m else 'farther'}.")
    P("   verdict: " + ("no sign error; (c) is dominated by benign alerts, which are farther from the training set "
                       "than the held-out attacks (held-out attacks near-copy benign training alerts, "
                       "audit_findings.txt A)." if ho_m < kb_m and NN.chk.max() < 1e-6 else
                       "held-out attacks are not closer than known-test benign alerts; inspect further."))
    P("")

    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text("\n".join(L) + "\n")
    print(f"[FOLLOWUP] wrote {out_file}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", default="runs/followup_run")
    ap.add_argument("--out", default="runs/followup.txt")
    ap.add_argument("--reference-dir", default="results")
    ap.add_argument("--protocol", default="P1_canon")
    a = ap.parse_args()
    run(a.run_dir, a.out, a.reference_dir, a.protocol)
