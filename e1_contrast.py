#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
E1 -- Paper-grade CONTRAST run (decomposed open-set AUROC) on a tabular NIDS dataset.

Purpose: produce the reportable contrast-case numbers for the audit paper, showing
whether the WARP "collapse" (high standard AUROC, below-chance novelty-vs-known)
appears on a standard flow benchmark. Mirrors the paper's decomposed-AUROC table.

For each held-out attack class (leave-one-class-out), it trains:
  - a BINARY benign-vs-attack MLP  -> embedding for Mahalanobis ("ours") and deep k-NN
  - a MULTI-CLASS MLP (benign + known attack classes) -> MSP and energy
and also fits Isolation Forest on the scaled features. For every method it reports
the three decomposed AUROCs (held-out vs ALL / vs known BENIGN / vs known ATTACKS)
and FPR95, per class and aggregated, with a sign test of "ours vs each baseline".

NOTE (honesty): this is a standalone paper-quality run, not merged_experiments.py.
The tabular detector is the analog of the WARP text pipeline; reconcile FPR95 /
split / seed conventions with merged_experiments.py before putting the row in a table.

Usage:
  python3 e1_contrast.py --dataset cicids2018 --csv /data/PyCharmMiscProject/cicids2018_nmsdoa_7class.csv --seeds 10 --out e1_cicids2018.csv
  python3 e1_contrast.py --dataset unsw --csv unsw_hf/train.csv unsw_hf/test.csv --seeds 10 --out e1_unsw.csv

Requires: numpy, pandas, scipy, scikit-learn, torch.
"""
import argparse, glob, sys, time
import numpy as np
import pandas as pd
from scipy.stats import rankdata, binomtest

CONFIGS = {
    "cicids2018": dict(cat_col="AttackType", label_col="Label", benign_token="Benign",
                       drop_cols=["Dst Port", "Timestamp"], categorical=[]),
    "unsw": dict(cat_col="attack_cat", label_col="label", benign_token="Normal",
                 drop_cols=["id", "srcip", "dstip", "sport", "dsport", "stime", "ltime"],
                 categorical=["proto", "service", "state"]),
    "cicids": dict(cat_col="Label", label_col=None, benign_token="BENIGN",
                   drop_cols=["Flow ID", "Source IP", "Destination IP", "Source Port",
                              "Destination Port", "Timestamp", "Fwd Header Length.1"],
                   categorical=[]),
}


def log(*a):
    print(*a, flush=True)


# ---------------- metrics ----------------
def auroc(pos, neg):
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    r = rankdata(np.concatenate([pos, neg]))
    return (r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2.0) / (len(pos) * len(neg))


def decomposed(sU, sSA, sSB):
    sSA, sSB = np.asarray(sSA), np.asarray(sSB)
    s_all = np.concatenate([sSA, sSB]) if len(sSA) + len(sSB) else sSA
    return dict(vs_all=auroc(sU, s_all), vs_benign=auroc(sU, sSB), vs_attacks=auroc(sU, sSA))


def fpr95(sU, sSA, sSB):
    # fraction of known-test (S_A u S_B) scoring >= the 5th percentile of held-out scores
    S = np.concatenate([np.asarray(sSA), np.asarray(sSB)])
    if len(sU) == 0 or len(S) == 0:
        return np.nan
    thr = np.percentile(sU, 5)
    return float((S >= thr).mean())


# ---------------- loading (chunked, per-class cap) ----------------
def load_capped(paths, cfg, cap, benign_mult, seed, chunksize=200_000):
    files = []
    for p in paths:
        files.extend(glob.glob(p))
    if not files:
        sys.exit(f"No CSV matched: {paths}")
    cat_col, btok = cfg["cat_col"], str(cfg["benign_token"]).lower()
    counts, buckets = {}, {}
    for f in files:
        for chunk in pd.read_csv(f, chunksize=chunksize, low_memory=False):
            chunk.columns = [c.strip() for c in chunk.columns]
            if cat_col not in chunk.columns:
                sys.exit(f"cat_col '{cat_col}' not found. Columns:\n{list(chunk.columns)}")
            cc = chunk[cat_col].astype(str).str.strip()
            for cls, sub in chunk.groupby(cc):
                keep = cap * benign_mult if str(cls).lower() == btok else cap
                have = counts.get(cls, 0)
                if have >= keep:
                    continue
                need = keep - have
                if len(sub) > need:
                    sub = sub.sample(need, random_state=seed)
                buckets.setdefault(cls, []).append(sub)
                counts[cls] = have + len(sub)
    df = pd.concat([pd.concat(v) for v in buckets.values()], ignore_index=True)
    df.columns = [c.strip() for c in df.columns]
    return df, files


def prepare_features(df, cfg):
    cat_col = cfg["cat_col"]
    cat = df[cat_col].astype(str).str.strip()
    benign = cat.str.lower() == str(cfg["benign_token"]).lower()
    if cfg.get("label_col") and cfg["label_col"] in df.columns:
        benign = benign | (pd.to_numeric(df[cfg["label_col"]], errors="coerce") == 0)
    cat = cat.where(~benign, "BENIGN")

    drop = set(cfg.get("drop_cols", [])) | {cat_col}
    if cfg.get("label_col"):
        drop.add(cfg["label_col"])
    feat = df.drop(columns=[c for c in drop if c in df.columns], errors="ignore").copy()
    # one-hot the (low-cardinality) categoricals, numeric-coerce the rest
    cats = [c for c in cfg.get("categorical", []) if c in feat.columns]
    if cats:
        feat = pd.get_dummies(feat, columns=cats, dummy_na=False)
    feat = feat.apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    keep = [c for c in feat.columns if feat[c].notna().mean() > 0.5]
    feat = feat[keep]
    X = feat.to_numpy(dtype=np.float32)
    med = np.nanmedian(X, axis=0)
    med = np.where(np.isnan(med), 0.0, med)
    X = np.where(np.isnan(X), med, X).astype(np.float32)
    return X, cat.to_numpy(), keep


# ---------------- models / scores ----------------
def train_mlp(Xtr, ytr, k, epochs, seed, emb_dim=64):
    import torch, torch.nn as nn
    torch.manual_seed(seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    class Net(nn.Module):
        def __init__(self, d, e, k):
            super().__init__()
            self.body = nn.Sequential(nn.Linear(d, 128), nn.ReLU(), nn.Linear(128, e), nn.ReLU())
            self.head = nn.Linear(e, k)

        def forward(self, x):
            z = self.body(x)
            return self.head(z), z

    net = Net(Xtr.shape[1], emb_dim, k).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
    cnt = np.bincount(ytr, minlength=k).astype(float)
    w = torch.tensor(cnt.sum() / np.maximum(cnt, 1), dtype=torch.float32, device=dev)
    lossf = nn.CrossEntropyLoss(weight=w)
    Xt, yt = torch.tensor(Xtr, device=dev), torch.tensor(ytr, dtype=torch.long, device=dev)
    net.train()
    n, bs = len(Xt), 512
    for _ in range(epochs):
        perm = torch.randperm(n, device=dev)
        for i in range(0, n, bs):
            b = perm[i:i + bs]
            opt.zero_grad()
            lg, _ = net(Xt[b])
            lossf(lg, yt[b]).backward()
            opt.step()
    net.eval()
    return net, dev


def emb_logits(net, dev, X):
    import torch
    with torch.no_grad():
        lg, e = net(torch.tensor(X, device=dev))
        return e.cpu().numpy(), lg.cpu().numpy()


def mahalanobis(emb_tr, yb, emb_te, lam=1e-3):
    means, cen = {}, []
    for c in (0, 1):
        m = emb_tr[yb == c].mean(0)
        means[c] = m
        cen.append(emb_tr[yb == c] - m)
    P = np.linalg.pinv(np.cov(np.vstack(cen).T) + lam * np.eye(emb_tr.shape[1]))
    out = np.full(len(emb_te), np.inf)
    for c in (0, 1):
        d = emb_te - means[c]
        out = np.minimum(out, np.einsum("ij,jk,ik->i", d, P, d))
    return out


def deep_knn(emb_tr, emb_te, k=5):
    from sklearn.neighbors import NearestNeighbors
    nn = NearestNeighbors(n_neighbors=min(k, len(emb_tr))).fit(emb_tr)
    d, _ = nn.kneighbors(emb_te)
    return d[:, -1]  # distance to k-th neighbour; higher = more novel


def msp_energy(logits, T=1.0):
    z = logits - logits.max(1, keepdims=True)
    ez = np.exp(z)
    msp = 1.0 - (ez / ez.sum(1, keepdims=True)).max(1)
    a = logits / T
    m = a.max(1, keepdims=True)
    energy = -T * (m.squeeze(1) + np.log(np.exp(a - m).sum(1)))
    return msp, energy


def iforest(Xtr, Xte, seed):
    from sklearn.ensemble import IsolationForest
    f = IsolationForest(n_estimators=200, random_state=seed, n_jobs=-1).fit(Xtr)
    return -f.score_samples(Xte)  # higher = more anomalous/novel


def split_indices(cat, held, seed):
    rng = np.random.RandomState(seed)
    isb, ish = cat == "BENIGN", cat == held
    isa = (~isb) & (~ish)

    def tvt(mask):
        ix = np.where(mask)[0]
        rng.shuffle(ix)
        n = len(ix)
        return ix[:int(.68 * n)], ix[int(.68 * n):int(.80 * n)], ix[int(.80 * n):]

    b_tr, b_va, b_te = tvt(isb)
    a_tr, a_va, a_te = tvt(isa)
    return dict(b_tr=b_tr, b_te=b_te, a_tr=a_tr, a_te=a_te, u=np.where(ish)[0])


METHODS = ["ours", "deep_knn", "iforest", "msp", "energy"]


def run_scenario(X, cat, held, seed, epochs, k):
    from sklearn.preprocessing import StandardScaler
    s = split_indices(cat, held, seed)
    tr = np.concatenate([s["b_tr"], s["a_tr"]])
    Xs = np.nan_to_num(StandardScaler().fit(X[tr]).transform(X), nan=0.0).astype(np.float32)

    yb = (cat != "BENIGN").astype(int)
    netB, dev = train_mlp(Xs[tr], yb[tr], 2, epochs, seed)
    embB_tr, _ = emb_logits(netB, dev, Xs[tr])

    emb = {n: emb_logits(netB, dev, Xs[s[n]])[0] for n in ("u", "a_te", "b_te")}

    known = [c for c in np.unique(cat) if c not in ("BENIGN", held)]
    cmap = {"BENIGN": 0}
    for i, c in enumerate(known, 1):
        cmap[c] = i
    ym = np.array([cmap.get(c, -1) for c in cat])
    trm = tr[ym[tr] >= 0]
    netM, dev = train_mlp(Xs[trm], ym[trm], len(cmap), epochs, seed)
    lg = {n: emb_logits(netM, dev, Xs[s[n]])[1] for n in ("u", "a_te", "b_te")}

    scores = {}
    scores["ours"] = {n: mahalanobis(embB_tr, yb[tr], emb[n]) for n in ("u", "a_te", "b_te")}
    scores["deep_knn"] = {n: deep_knn(embB_tr, emb[n], k) for n in ("u", "a_te", "b_te")}
    scores["iforest"] = {n: iforest(Xs[tr], Xs[s[n]], seed) for n in ("u", "a_te", "b_te")}
    me = {n: msp_energy(lg[n]) for n in ("u", "a_te", "b_te")}
    scores["msp"] = {n: me[n][0] for n in ("u", "a_te", "b_te")}
    scores["energy"] = {n: me[n][1] for n in ("u", "a_te", "b_te")}

    out = {}
    for mth in METHODS:
        sU, sA, sB = scores[mth]["u"], scores[mth]["a_te"], scores[mth]["b_te"]
        d = decomposed(sU, sA, sB)
        d["fpr95"] = fpr95(sU, sA, sB)
        out[mth] = d
    out["_n"] = dict(n_held=len(s["u"]), n_known_attack=len(s["a_te"]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=list(CONFIGS))
    ap.add_argument("--csv", nargs="+", required=True)
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--max-per-class", type=int, default=20000)
    ap.add_argument("--benign-mult", type=int, default=3)
    ap.add_argument("--knn-k", type=int, default=5)
    ap.add_argument("--min-class", type=int, default=30)
    ap.add_argument("--out", default="e1_results.csv")
    args = ap.parse_args()

    df, files = load_capped(args.csv, CONFIGS[args.dataset],
                            args.max_per_class, args.benign_mult, seed=0)
    X, cat, feats = prepare_features(df, CONFIGS[args.dataset])
    log(f"[load] {len(files)} file(s) -> {X.shape[0]:,} rows x {X.shape[1]} features")
    vals, cnts = np.unique(cat, return_counts=True)
    log("[classes] " + ", ".join(f"{v}:{c}" for v, c in zip(vals, cnts)))

    attacks = [c for c in np.unique(cat) if c != "BENIGN" and (cat == c).sum() >= args.min_class]
    if len(attacks) < 2:
        sys.exit(f"Need >=2 attack classes; found {attacks}")

    rows, t0 = [], time.time()
    for seed in range(args.seeds):
        for held in attacks:
            r = run_scenario(X, cat, held, seed, args.epochs, args.knn_k)
            for mth in METHODS:
                rows.append(dict(dataset=args.dataset, seed=seed, held=held, method=mth,
                                 **r[mth], **r["_n"]))
        log(f"  seed{seed} done ({(time.time()-t0)/60:.1f} min)")

    res = pd.DataFrame(rows)
    res.to_csv(args.out, index=False)
    log(f"\n[done] {len(res)} rows -> {args.out}  ({(time.time()-t0)/60:.1f} min)\n")

    # ---- aggregate table: scenario = held-out class (mean over seeds), then mean over classes ----
    log("================  DECOMPOSED AUROC (CONTRAST TABLE)  ================")
    log(f"{'method':<10} {'vs_all':>8} {'vs_benign':>10} {'vs_attacks':>11} {'FPR95':>7}")
    agg = {}
    for mth in METHODS:
        sub = res[res.method == mth]
        per_class = sub.groupby("held").mean(numeric_only=True)
        agg[mth] = per_class
        log(f"{mth:<10} {per_class.vs_all.mean():8.3f} {per_class.vs_benign.mean():10.3f} "
            f"{per_class.vs_attacks.mean():11.3f} {per_class.fpr95.mean():7.3f}")

    ours = agg["ours"]["vs_attacks"]
    log("\n--- sign test: does 'ours' novelty beat each baseline on vs_attacks? ---")
    for mth in METHODS:
        if mth == "ours":
            continue
        base = agg[mth]["vs_attacks"]
        common = ours.index.intersection(base.index)
        wins = int((ours[common] > base[common]).sum())
        n = len(common)
        p = binomtest(wins, n).pvalue if n else np.nan
        log(f"  ours > {mth:<9}: {wins}/{n} classes (sign-test p={p:.3f})")

    oa = agg["ours"]
    gap = oa["vs_all"].mean() - oa["vs_attacks"].mean()
    log("\n================  READING  ================")
    log(f"ours: standard(vs all)={oa['vs_all'].mean():.3f}  novelty(vs known attacks)="
        f"{oa['vs_attacks'].mean():.3f}  gap={gap:.3f}")
    if oa["vs_attacks"].mean() <= 0.55 and oa["vs_all"].mean() >= 0.85:
        log("=> COLLAPSE present (like WARP): high standard, failed novelty.")
    elif gap <= 0.10:
        log("=> NO COLLAPSE: standard and novelty agree. Clean CONTRAST case for the paper")
        log("   (the decomposed metric does NOT flag a gap when there is no artifact).")
    else:
        log("=> PARTIAL gap; inspect per-class below.")
    log("\nPer-class 'ours' novelty (vs known attacks):")
    for cls, v in oa["vs_attacks"].items():
        log(f"    {cls:<20} {v:.3f}")


if __name__ == "__main__":
    main()
