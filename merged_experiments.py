#!/usr/bin/env python3
"""
merged_experiments.py -- WARP Falco open-set and triage audit: the full grid of the paper.

Re-uses the tokenizer, vocabulary, sanitiser, Transformer, NT-Xent loss and the pooled-covariance
Mahalanobis class of k8s_falco_contrastive_ood_v2.py (imported, not copied), and adds:

  * canonical format  : "rule:<fired rule id> key=value ..." built from the parenthesised field list,
                        no severity word, no description/output sentence, no trailing -pk block,
                        then the v2 sanitiser (POD, CONTAINER, IPADDR, UUID, HASH/HEXID).
  * fired rule        : parsed from the alert header sentence (benign = rule output message,
                        attack = rule description) -- never from rule_name.
  * pod-exclusive     : known data split by pod 68/12/20 (GroupShuffleSplit, as v2), then every
                        pod that produced a held-out alert is removed from train/val; held-out
                        alerts go to test only. Pods of alerts that carry only a container id are
                        resolved through rows where the same container id appears with k8s.pod.
  * protocols         : P1_orig   (v2 text, v2 grouping, no pod check  = "original")
                        P1_podex  (v2 text, pod-exclusive)
                        P1_canon  (canonical text, pod-exclusive)
                        (P2 is not run on WARP: every attack's canonical field list copies a
                         benign alert -> see <out>/audit_findings.txt)
  * novelty           : Mahalanobis with class-centred shared covariance + 1e-3 I (ours);
                        pooled np.cov (v2) as ablation; ECDF on validation; theta_q quantiles.
  * baselines         : template novelty, TF-IDF NN, Isolation Forest (TF-IDF), MSP, energy,
                        deep kNN (k=10), ours without SSL (P1_canon, 5 seeds).
  * split             : the largest benign pod (103k alerts) is always assigned to TRAIN, the
                        remaining pods are split 68/12/20; pod-exclusive removal still applies.
  * seeds             : 10 for P1_canon (main protocol), 5 for P1_orig, P1_podex, no-SSL.
  * triage            : impact from fired rule + alert fields only (paper Table 2 / Eq. 4);
                        random, Falco priority, C, N, I, C+N, C+I, N+I, C+N+I, plus the
                        validation-tuned simplex weights; 100 tie-breaking permutations.
  * metrics           : per event and per unique (model-input) text.

Results are appended to <out>/*.csv after every (protocol, held-out set, seed), and a finished
key is skipped on restart. --aggregate-only rebuilds <out>/tables.tex.

  python3 merged_experiments.py --csv data/clean_falco_alerts.csv --out runs/grid
"""
import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import wilcoxon
from sklearn.ensemble import IsolationForest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import GroupShuffleSplit

sys.path.insert(0, str(Path(__file__).resolve().parent))
import followup_analysis  # noqa: E402
import k8s_falco_contrastive_ood_v2 as v2  # noqa: E402  (tokenizer, model, loss, sanitiser)

# ---------------------------------------------------------------------------------------------
# Fired-rule parsing (header sentence -> Falco rule).  Benign alerts carry the rule OUTPUT message,
# attack alerts carry the rule DESCRIPTION (audit artifact A2).  Prefix match, longest first.
# ---------------------------------------------------------------------------------------------
HEADER_TO_RULE = {
    # benign output messages (Falco default rules)
    "Unexpected connection to K8s API Server from container": "Contact K8S API Server From Container",
    "File created below /dev by untrusted program": "Create files below dev",
    "Database-related program spawned process other than itself": "DB program spawned process",
    "Shell history had been deleted or renamed": "Delete or rename shell history",
    "Package management process launched in container": "Launch Package Management Process in Container",
    "Privileged container started": "Launch Privileged Container",
    "Container with sensitive mount started": "Launch Sensitive Mount Container",
    "Directory below known binary directory created": "Mkdir binary dirs",
    "File below known binary directory renamed/removed": "Modify binary dirs",
    "Unexpected setuid call by non-sudo, non-root program": "Non sudo setuid",
    "Sensitive file opened for reading by trusted program after startup": "Read sensitive file trusted after startup",
    "Sensitive file opened for reading by non-trusted program": "Read sensitive file untrusted",
    "Shell spawned by untrusted binary": "Run shell untrusted",
    "Known system binary sent/received network traffic": "System procs network activity",
    "System user ran an interactive command": "System user interactive",
    "A shell was spawned in a container with an attached terminal": "Terminal shell in container",
    "User management binary command run outside of container": "User mgmt binaries",
    "File below a known binary directory opened for writing": "Write below binary dir",
    "File below /etc opened for writing": "Write below etc",
    "File below a monitored directory opened for writing": "Write below monitored dir",
    "File below / or /root opened for writing": "Write below root",
    "Rpm database opened for writing by a non-rpm program": "Write below rpm database",
    # attack rule descriptions (Falco default rules, desc: field)
    "an attempt to read any sensitive file (e.g. files containing user/password/authentication information). Exceptions are made for known trusted programs": "Read sensitive file untrusted",
    "an attempt to read any sensitive file": "Read sensitive file untrusted",
    "Detect kernel module was injected": "Linux Kernel Module Injection Detected",
    "Any attempt to read files below ssh directories by non-ssh programs": "Read ssh information",
    "an attempt to write to the rpm database by any non-rpm related program": "Write below rpm database",
    "creating any files below /dev other than known programs that manage devices": "Create files below dev",
    "an attempt to write to any file below a set of binary directories": "Write below binary dir",
    "Detect attempts to read shell configuration files by non-shell programs": "Read Shell Configuration File",
    "Detect traffic to image outside local subnet": "Network Connection outside Local Subnet",
    "Detect clearing of critical log files": "Clear Log Activities",
    "Privilege escalation vulnerability affecting sudo": "Sudo Potential Privilege Escalation",
    "Detect grep private keys or passwords activity": "Search Private Keys or Passwords",
    "New executable created in a container due to chmod": "Container Drift Detected (chmod)",
    "Detect outbound connection to command & control servers": "Outbound Connection to C2 Servers",
    "Detect shell history deletion": "Delete or rename shell history",
    "New executable created in a container due to open+create": "Container Drift Detected (open+create)",
    "Package management process ran inside container": "Launch Package Management Process in Container",
    "an attempt to write to any file below /etc": "Write below etc",
    "Netcat Program runs inside container that allows remote code execution": "Netcat Remote Code Execution in Container",
    "an attempt to create a directory below a set of binary directories": "Mkdir binary dirs",
    "Detect file system mount happened inside a privilegd container": "Mount Launched in Privileged Container",
    "Miners typically specify the mining pool to connect to with a URI that begins with 'stratum+tcp'": "Detect crypto miners using the Stratum protocol",
    "Detect process running to clear bulk data from disk": "Remove Bulk Data from Disk",
    "Detect the initial process started by a container that is not in a list of allowed containers": "Launch Disallowed Container",
    "Detect a k8s client tool executed inside a container": "Kubernetes Client Tool Launched in Container",
    "Detect a successful unprivileged userfaultfd syscall": "Unprivileged Delegation of Page Faults Handling to a Userspace Process",
    "an attempt to write to any file below a set of monitored directories": "Write below monitored dir",
    "Miners typically connect to miner pools on common ports": "Detect outbound connections to common miner pool ports",
    "an attempt to modify any file below a set of binary directories": "Modify binary dirs",
    "an attempt to write to any file directly below / or /root": "Write below root",
    "Detect traffic that is not to authorized server process and port": "Outbound or Inbound Traffic not to Authorized Server Process and Port",
    "Detect redirecting stdout/stdin to network connection in container": "Redirect STDOUT/STDIN to Network Connection in Container",
    "Detect bash history deletion": "Delete Bash History",
    "Detect file system debugger debugfs launched inside a privileged container": "Debugfs Launched in Privileged Container",
}
_HDR_PREFIXES = sorted(HEADER_TO_RULE, key=len, reverse=True)

SEVERITIES = ["Emergency", "Alert", "Critical", "Error", "Warning", "Notice", "Informational", "Info", "Debug"]
PRIORITY = {"Emergency": 7, "Alert": 6, "Critical": 5, "Error": 4, "Warning": 3, "Notice": 2,
            "Informational": 1, "Info": 1, "Debug": 0}
TIME_RE = re.compile(r"^\s*(?:\d{1,2}:)?\d{1,2}:\d{2}(?:\.\d+)?:\s*")
SEV_RE = re.compile(r"^(" + "|".join(SEVERITIES) + r")\s+")
FIELD_START_RE = re.compile(r"\((?=[A-Za-z_][\w.\[\]]*=)")
KV_RE = re.compile(r"(?:^|(?<=\s))([A-Za-z_][\w.\[\]]*)=")
KEY_ALIASES = {"container_id": "container"}


def parse_alert(text):
    """-> severity, header, fired_rule, ordered first-occurrence (key, value) of the field list."""
    t = str(text).replace("\\n", " ").replace("\n", " ")
    t = TIME_RE.sub("", t)
    m = SEV_RE.match(t)
    sev = m.group(1) if m else ""
    t = t[m.end():] if m else t
    fm = FIELD_START_RE.search(t)
    if fm is None:
        header, body = t.strip(), ""
    else:
        header = t[:fm.start()].strip()
        depth, end = 0, None
        for i in range(fm.start(), len(t)):
            if t[i] == "(":
                depth += 1
            elif t[i] == ")":
                depth -= 1
                if depth == 0:
                    end = i
                    break
        if end is None:
            end = t.rfind(")") if t.rfind(")") > fm.start() else len(t)
        body = t[fm.start() + 1:end]
    rule = None
    for p in _HDR_PREFIXES:
        if header.startswith(p):
            rule = HEADER_TO_RULE[p]
            break
    fields, seen = [], set()
    ms = list(KV_RE.finditer(body))
    for j, km in enumerate(ms):
        k = KEY_ALIASES.get(km.group(1), km.group(1))
        v = body[km.end(): ms[j + 1].start() if j + 1 < len(ms) else len(body)].strip()
        if k in seen:
            continue
        seen.add(k)
        fields.append((k, v))
    return sev, header, rule, fields


def rule_token(rule):
    return "rule:" + re.sub(r"[^a-z0-9]+", "_", rule.lower()).strip("_")


def canonical_text(rule, fields):
    s = rule_token(rule) + " " + " ".join(f"{k}={v}" for k, v in fields)
    return v2.sanitize_falco_text(s)


# ---------------------------------------------------------------------------------------------
# Label-free impact model (paper Table 2, Eq. 4).  Inputs: parsed fired rule + alert fields ONLY.
# Rules not named literally in Table 2 are assigned to the indicator whose
# behaviour they detect (e.g. Mount/Debugfs Launched in Privileged Container -> privileged
# container).  Rules matching no indicator (miners, C2, kernel module, ...) get only field-based
# indicators.  Fixed before any experiment; identical for all datasets.
# ---------------------------------------------------------------------------------------------
RULE_LEVEL = {
    # critical 1.00 : privileged container / sensitive host mount
    "Launch Privileged Container": 1.00,
    "Mount Launched in Privileged Container": 1.00,
    "Debugfs Launched in Privileged Container": 1.00,
    "Launch Sensitive Mount Container": 1.00,
    # high 0.75 : K8s API access, binary-dir modification, user-management binaries
    "Contact K8S API Server From Container": 0.75,
    "Kubernetes Client Tool Launched in Container": 0.75,
    "Modify binary dirs": 0.75,
    "Write below binary dir": 0.75,
    "Mkdir binary dirs": 0.75,
    "User mgmt binaries": 0.75,
    # medium 0.50 : writes below / or /etc, deletion of shell history or logs
    "Write below root": 0.50,
    "Write below etc": 0.50,
    "Delete or rename shell history": 0.50,
    "Delete Bash History": 0.50,
    "Clear Log Activities": 0.50,
    # low 0.25 : interactive shell, package management
    "Terminal shell in container": 0.25,
    "Run shell untrusted": 0.25,
    "System user interactive": 0.25,
    "Launch Package Management Process in Container": 0.25,
}
SENSITIVE_MOUNT_SRC = {"/", "/etc", "/proc", "/var/run/docker.sock", "/run/docker.sock",
                       "/var/run/containerd/containerd.sock", "/run/containerd/containerd.sock",
                       "/var/run/crio/crio.sock", "/run/crio/crio.sock"}
USER_MGMT = {"useradd", "userdel", "usermod", "adduser", "deluser", "groupadd", "groupdel", "groupmod",
             "addgroup", "delgroup", "passwd", "chpasswd", "chage", "chfn", "chsh", "gpasswd", "newusers",
             "vipw", "vigr", "shadowconfig", "pwck", "grpck"}
PKG_MGMT = {"apt", "apt-get", "aptitude", "dpkg", "yum", "rpm", "dnf", "apk", "zypper", "pip", "pip3",
            "npm", "gem"}
DISCOVERY = {"whoami", "id", "uname", "hostname", "ps", "netstat", "ss", "ifconfig", "ls", "find", "env",
             "printenv", "lsof", "w", "who", "nmap"}
SHELLS = {"bash", "sh", "zsh", "dash", "ksh", "ash", "csh", "tcsh"}
BIN_DIRS = ("/bin/", "/sbin/", "/usr/bin/", "/usr/sbin/", "/usr/local/bin/", "/usr/local/sbin/")
CTRL_NS = {"kube-system", "kube-public", "kube-node-lease"}
SA_PATH = "/var/run/secrets/kubernetes.io/serviceaccount"
DELTA = 0.25


def _first_tok(v):
    v = (v or "").strip()
    if not v or v == "<NA>":
        return ""
    return os.path.basename(v.split()[0])


def impact_score(rule, fields):
    f = dict(fields)
    levels = []
    if rule in RULE_LEVEL:
        levels.append(RULE_LEVEL[rule])
    # critical: host namespaces, sensitive host mounts, kubelet/control-plane files
    for k in ("hostpid", "hostnetwork", "hostipc", "container.privileged", "privileged"):
        if f.get(k, "").lower() == "true":
            levels.append(1.0)
    mounts = f.get("mounts", "")
    if mounts and mounts != "<NA>":
        for mnt in mounts.split(","):
            if mnt.split(":")[0] in SENSITIVE_MOUNT_SRC:
                levels.append(1.0)
                break
    paths = [f.get(k, "") for k in ("file", "fd.name", "name", "path", "oldpath", "newpath")]
    if any(p.startswith(("/var/lib/kubelet", "/etc/kubernetes")) for p in paths):
        levels.append(1.0)
    # high: API access, SA token read, binary dirs, user-management binaries
    conn = f.get("connection", "")
    if "->10.96.0.1:443" in conn or ":6443" in conn:
        levels.append(0.75)
    if any(SA_PATH in p for p in paths):
        levels.append(0.75)
    if any(p.startswith(BIN_DIRS) for p in paths):
        levels.append(0.75)
    procs = {_first_tok(f.get(k, "")) for k in ("command", "cmdline", "proc.name", "program", "shell")}
    if procs & USER_MGMT:
        levels.append(0.75)
    # medium: writes below /etc (path based; rule based above)
    if any(p.startswith("/etc/") for p in paths) and rule in ("Write below etc", "Write below root"):
        levels.append(0.5)
    # low: interactive shell, package management, discovery
    if procs & PKG_MGMT:
        levels.append(0.25)
    if procs & DISCOVERY:
        levels.append(0.25)
    if f.get("terminal", "0") not in ("0", "", "<NA>") and procs & SHELLS:
        levels.append(0.25)
    if not levels:
        return 0.0
    ctx = f.get("k8s.ns", "") in CTRL_NS or SA_PATH in mounts
    return float(min(1.0, max(levels) + DELTA * ctx))


# ---------------------------------------------------------------------------------------------
# Data preparation
# ---------------------------------------------------------------------------------------------
POD_RE = re.compile(r"\bk8s\.pod=([^\s\)]+)")
CID_RE = re.compile(r"\b(?:container_id|container)=([0-9a-f]{12})\b")


def prepare(csv_path):
    d = pd.read_csv(csv_path, low_memory=False)
    d = d.dropna(subset=["alert_text", "label", "rule_name"]).reset_index(drop=True)
    d["_y"] = v2.normalize_binary_label(d["label"])
    parsed = [parse_alert(t) for t in d["alert_text"].tolist()]
    d["sev"] = [p[0] for p in parsed]
    d["header"] = [p[1] for p in parsed]
    d["fired_rule"] = [p[2] for p in parsed]
    fields = [p[3] for p in parsed]
    bad = d["fired_rule"].isna()
    if bad.any():
        ex = d.loc[bad, "header"].value_counts().head(10)
        raise SystemExit("STOP: fired rule could not be parsed for %d alerts, e.g.\n%s" % (bad.sum(), ex))
    d["text_orig"] = d["alert_text"].astype(str).map(v2.sanitize_falco_text)
    d["text_canon"] = [canonical_text(r, f) for r, f in zip(d["fired_rule"], fields)]
    keys_all = d["alert_text"].astype(str).map(lambda t: " ".join(KV_RE.findall(t)))
    d["tpl_orig"] = d["sev"] + " " + d["header"] + " || " + keys_all
    d["tpl_canon"] = [rule_token(r) + " || " + " ".join(k for k, _ in f) for r, f in zip(d["fired_rule"], fields)]
    d["impact"] = [impact_score(r, f) for r, f in zip(d["fired_rule"], fields)]
    d["priority"] = d["sev"].map(PRIORITY).fillna(-1).astype(int)
    d["ts"] = pd.to_datetime(d["timestamp"], errors="coerce", utc=True).astype("int64")
    # groups: v2 (k8s.pod string incl. literal <NA>, else row) and resolved pods (for pod-exclusive)
    raw_pod = d["alert_text"].astype(str).str.extract(POD_RE)[0]
    d["group_v2"] = np.where(raw_pod.notna(), "POD::" + raw_pod.fillna(""), "ROW::" + d.index.astype(str))
    pod = raw_pod.where(raw_pod != "<NA>")
    cid = d["alert_text"].astype(str).str.extract(CID_RE)[0]
    cmap = pd.DataFrame({"c": cid, "p": pod}).dropna().drop_duplicates()
    amb = cmap.groupby("c").p.nunique()
    if (amb > 1).any():
        print("[WARN] %d container ids map to >1 pod; using the first" % int((amb > 1).sum()))
    cmap = cmap.drop_duplicates("c").set_index("c").p
    res = pod.copy()
    m = res.isna() & cid.notna()
    res[m] = cid[m].map(cmap)
    d["group_pod"] = np.where(res.notna(), "POD::" + res.fillna(""),
                              np.where(cid.notna(), "CID::" + cid.fillna(""), "ROW::" + d.index.astype(str)))
    d["pod_resolved_from_cid"] = (pod.isna() & res.notna()).astype(int)
    return d


def holdout_sets(d, min_attacks=30):
    att = d[d["_y"] == 1]
    p1 = att.groupby("rule_name").size()
    return [str(r) for r in p1[p1 >= min_attacks].sort_values(ascending=False).index]


def largest_benign_pod(d):
    b = d[(d["_y"] == 0) & d["group_pod"].str.startswith("POD::")]
    return b["group_pod"].value_counts().idxmax()


PROTOCOLS = {
    #            holdout  text          tpl          split
    "P1_orig":  ("P1", "text_orig", "tpl_orig", "orig"),
    "P1_podex": ("P1", "text_orig", "tpl_orig", "podex"),
    "P1_canon": ("P1", "text_canon", "tpl_canon", "podex"),
}
MAIN_PROTOCOL = "P1_canon"


def heldout_mask(d, kind, h):
    col = "rule_name" if kind == "P1" else "fired_rule"
    return ((d[col].astype(str) == h) & (d["_y"] == 1)).to_numpy()


def _npods(groups):
    return sum(1 for g in groups if str(g).startswith("POD::"))


def make_split(d, protocol, h, seed, max_attempts=200):
    """Returns part array: 0 train, 1 val, 2 known-test, 3 held-out test, -1 unused; plus info."""
    kind, _, _, mode = PROTOCOLS[protocol]
    gcol = "group_v2" if mode == "orig" else "group_pod"
    ho = heldout_mask(d, kind, h)
    known_idx = np.where(~ho)[0]
    groups = d[gcol].to_numpy()
    y = d["_y"].to_numpy()
    ho_groups = set(groups[ho])
    big = largest_benign_pod(d)          # same "POD::<name>" string in both groupings
    big_mask = groups[known_idx] == big
    forced, rest = known_idx[big_mask], known_idx[~big_mask]
    for attempt in range(max_attempts):
        gss1 = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=seed + attempt)
        tv, te = next(gss1.split(rest, groups=groups[rest]))
        tv, te = rest[tv], rest[te]
        gss2 = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=seed + 1000 + attempt)
        tr, va = next(gss2.split(tv, groups=groups[tv]))
        tr, va = np.sort(np.concatenate([tv[tr], forced])), tv[va]
        n_drop = 0
        if mode == "podex":
            keep_tr = ~np.isin(groups[tr], list(ho_groups))
            keep_va = ~np.isin(groups[va], list(ho_groups))
            n_drop = int((~keep_tr).sum() + (~keep_va).sum())
            tr, va = tr[keep_tr], va[keep_va]
        if all(len(np.unique(y[s])) == 2 for s in (tr, va, te)):
            part = np.full(len(d), -1, dtype=np.int8)
            part[tr], part[va], part[te] = 0, 1, 2
            part[ho] = 3
            # leak checks
            assert not (ho & (part < 2)).any()
            gtr, gva, gte = set(groups[tr]), set(groups[va]), set(groups[te])
            assert not (gtr & gva or gtr & gte or gva & gte)
            if mode == "podex":
                assert not ((gtr | gva) & ho_groups)
            info = dict(attempt=attempt, largest_pod=big.split("::", 1)[1],
                        largest_pod_alerts=int(len(forced)),
                        largest_pod_in_train=int(big in gtr),
                        largest_pod_dropped_heldout=int(big in ho_groups and mode == "podex"),
                        pods_train=_npods(gtr), pods_val=_npods(gva), pods_knowntest=_npods(gte),
                        pods_heldout=_npods(ho_groups),
                        n_train=len(tr), n_val=len(va), n_knowntest=len(te),
                        n_heldout=int(ho.sum()), n_dropped_heldout_pods=n_drop,
                        n_train_attack=int(y[tr].sum()), n_val_attack=int(y[va].sum()),
                        n_knowntest_attack=int(y[te].sum()),
                        heldout_pods_in_train=int(len(gtr & ho_groups)))
            return part, info
    raise RuntimeError(f"STOP: no {mode} split with both classes in train/val/test for {protocol}/{h}/seed {seed}")


# ---------------------------------------------------------------------------------------------
# Model training (v2 model / loss / vocab; pre-encoded tensors, GPU token masking)
# ---------------------------------------------------------------------------------------------
def encode_texts(vocab, texts, max_len):
    uniq, inv = np.unique(np.asarray(texts, dtype=object), return_inverse=True)
    ids = np.array([vocab.encode(t, max_len) for t in uniq], dtype=np.int64)
    return torch.from_numpy(ids[inv])


def mask_tokens(x, p, unk_id, pad_id):
    """Same augmentation as v2 FalcoDataset._aug: content tokens (not CLS, not PAD) -> UNK w.p. p."""
    m = (torch.rand(x.shape, device=x.device) < p) & (x != pad_id)
    m[:, 0] = False
    return torch.where(m, torch.full_like(x, unk_id), x)


def train_model(X, y, vocab, a, device, ssl=True):
    model = v2.FalcoTransformer(vocab_size=len(vocab), max_len=a.max_len, d_model=a.d_model, nhead=a.heads,
                                num_layers=a.layers, dim_ff=a.ff_dim, dropout=a.dropout,
                                proj_dim=a.proj_dim).to(device)
    unk, pad = vocab.stoi[vocab.UNK], vocab.stoi[vocab.PAD]
    use_amp = device.type == "cuda"
    n = len(X)
    Xd = X.to(device)
    yd = torch.as_tensor(y, dtype=torch.long, device=device)
    if ssl:
        opt = torch.optim.AdamW(model.parameters(), lr=a.lr_ssl, weight_decay=a.weight_decay)
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
        model.train()
        for ep in range(a.epochs_ssl):
            perm = torch.randperm(n, device=device)
            losses = []
            for i in range(0, n - a.batch_size + 1, a.batch_size):  # drop_last=True as v2
                xb = Xd[perm[i:i + a.batch_size]]
                v1, v2b = mask_tokens(xb, a.token_drop, unk, pad), mask_tokens(xb, a.token_drop, unk, pad)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=use_amp):
                    _, p1, _ = model(v1)
                    _, p2, _ = model(v2b)
                    loss = v2.nt_xent_loss(p1, p2, a.temperature)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                losses.append(loss.item())
            print(f"    [SSL] epoch {ep + 1}/{a.epochs_ssl} loss={np.mean(losses):.4f}", flush=True)
    counts = np.bincount(y, minlength=2).astype(float)
    w = torch.tensor(counts.sum() / (2.0 * np.maximum(counts, 1)), dtype=torch.float32, device=device)
    loss_fn = nn.CrossEntropyLoss(weight=w)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr_cls, weight_decay=a.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    model.train()
    for ep in range(a.epochs_cls):
        perm = torch.randperm(n, device=device)
        losses = []
        for i in range(0, n, a.batch_size):
            idx = perm[i:i + a.batch_size]
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits, _, _ = model(Xd[idx])
                loss = loss_fn(logits.float(), yd[idx])
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            losses.append(loss.item())
        print(f"    [CLS] epoch {ep + 1}/{a.epochs_cls} loss={np.mean(losses):.4f}", flush=True)
    return model


@torch.no_grad()
def embed(model, X, device, bs=2048):
    model.eval()
    H, L = [], []
    for i in range(0, len(X), bs):
        logits, _, z = model(X[i:i + bs].to(device))
        H.append(z.float().cpu())
        L.append(logits.float().cpu())
    return torch.cat(H).numpy().astype(np.float64), torch.cat(L).numpy().astype(np.float64)


class ClassCentredMahalanobis:
    """Lee et al. 2018: class means + shared covariance of class-centred embeddings (+lambda I)."""

    def __init__(self, shrinkage=1e-3):
        self.shrinkage = shrinkage

    def fit(self, X, y):
        self.means = {int(c): X[y == c].mean(0) for c in np.unique(y)}
        Xc = X - np.stack([self.means[int(c)] for c in y])
        cov = Xc.T @ Xc / len(X) + np.eye(X.shape[1]) * self.shrinkage
        self.precision = np.linalg.pinv(cov)
        return self

    def score(self, X):
        return np.min(np.stack([np.einsum("bi,ij,bj->b", X - mu, self.precision, X - mu)
                                for mu in self.means.values()], 1), 1)


# ---------------------------------------------------------------------------------------------
# Baselines
# ---------------------------------------------------------------------------------------------
def tfidf_scores(train_texts, test_texts, seed):
    tr_u = np.unique(np.asarray(train_texts, dtype=object))
    te_u, inv = np.unique(np.asarray(test_texts, dtype=object), return_inverse=True)
    vec = TfidfVectorizer(tokenizer=v2.tokenize, lowercase=False, token_pattern=None, min_df=1, sublinear_tf=True)
    A = vec.fit_transform(tr_u)
    B = vec.transform(te_u)
    best = np.zeros(B.shape[0])
    for i in range(0, B.shape[0], 2000):
        best[i:i + 2000] = (B[i:i + 2000] @ A.T).max(axis=1).toarray().ravel()
    nn_score = 1.0 - best
    iso = IsolationForest(n_estimators=200, random_state=seed, n_jobs=-1).fit(A)
    if_score = -iso.score_samples(B)
    return nn_score[inv], if_score[inv]


def tfidf_nn_detail(train_texts, train_y, test_texts):
    """Nearest TF-IDF training text per test alert: (cosine similarity, attack share of that train text)."""
    tr = pd.DataFrame({"t": np.asarray(train_texts, dtype=object), "y": train_y}).groupby("t", sort=True).y.mean()
    te_u, inv = np.unique(np.asarray(test_texts, dtype=object), return_inverse=True)
    vec = TfidfVectorizer(tokenizer=v2.tokenize, lowercase=False, token_pattern=None, min_df=1, sublinear_tf=True)
    A = vec.fit_transform(tr.index.to_numpy(dtype=object))
    B = vec.transform(te_u)
    sim, arg = np.zeros(B.shape[0]), np.zeros(B.shape[0], dtype=np.int64)
    for i in range(0, B.shape[0], 2000):
        S = B[i:i + 2000] @ A.T
        sim[i:i + 2000] = S.max(axis=1).toarray().ravel()
        arg[i:i + 2000] = np.asarray(S.argmax(axis=1)).ravel()
    return sim[inv], tr.to_numpy()[arg][inv]


def deep_knn(train_emb, train_texts, test_emb, k=10, device="cpu"):
    _, first = np.unique(np.asarray(train_texts, dtype=object), return_index=True)
    A = torch.tensor(train_emb[first], dtype=torch.float32, device=device)
    A = F.normalize(A, dim=1)
    B = F.normalize(torch.tensor(test_emb, dtype=torch.float32, device=device), dim=1)
    kk = min(k, len(A))
    out = []
    for i in range(0, len(B), 4096):
        dist = torch.cdist(B[i:i + 4096], A)
        out.append(dist.topk(kk, largest=False).values[:, -1].cpu())
    return torch.cat(out).numpy()


# ---------------------------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------------------------
def det_metrics(y_ood, s):
    return dict(auroc=v2.safe_auc(y_ood, s), aupr=v2.safe_aupr(y_ood, s), fpr95=v2.fpr_at_95_tpr(y_ood, s))


def unique_view(texts, arrays_max, arrays_first):
    """Collapse to unique texts: arrays_max aggregated with max, arrays_first take the first value."""
    df = pd.DataFrame({"__text__": texts})
    for k, v in {**arrays_max, **arrays_first}.items():
        assert k != "__text__"
        df[k] = v
    agg = {k: "max" for k in arrays_max}
    agg.update({k: "first" for k in arrays_first})
    return df.groupby("__text__", sort=False).agg(agg)


def ecdf(val, x):
    s = np.sort(val)
    return np.searchsorted(s, x, side="right") / len(s)


def ranking_metrics(score_keys, attack, heldout, Ks, n_perm, rng):
    """score_keys: list of arrays, primary first (descending). Random tie-break per permutation."""
    n = len(attack)
    n_att, n_ho = attack.sum(), heldout.sum()
    Kmax = max(Ks)
    disc = 1.0 / np.log2(np.arange(2, Kmax + 2))
    acc = {K: np.zeros(4) for K in Ks}
    # exact top-Kmax under random tie-breaking: only alerts whose primary key is >= the Kmax-th
    # largest primary value can enter the top Kmax, so sort just those candidates.
    prim = np.asarray(score_keys[0], float)
    if n > Kmax:
        thr = np.partition(prim, n - Kmax)[n - Kmax]
        cand = np.where(prim >= thr)[0]
    else:
        cand = np.arange(n)
    keys_c = [np.asarray(k, float)[cand] for k in score_keys]
    for _ in range(n_perm):
        r = rng.random(len(cand))
        order = cand[np.lexsort([r] + [-k for k in reversed(keys_c)])[:Kmax]]
        a, h = attack[order], heldout[order]
        for K in Ks:
            kk = min(K, n)
            idcg = disc[:min(K, int(n_att))].sum()
            acc[K] += [a[:kk].mean(), h[:kk].sum() / max(n_ho, 1),
                       (a[:kk] * disc[:kk]).sum() / idcg if idcg > 0 else np.nan, 0]
    return {K: acc[K] / n_perm for K in Ks}


def simplex(step=0.1):
    m = int(round(1 / step))
    return [(i / m, j / m, (m - i - j) / m) for i in range(m + 1) for j in range(m + 1 - i)]


# ---------------------------------------------------------------------------------------------
# One (protocol, held-out set, seed)
# ---------------------------------------------------------------------------------------------
def run_one(d, protocol, h, seed, a, device):
    t0 = time.time()
    kind, tcol, tplcol, mode = PROTOCOLS[protocol]
    v2.seed_everything(seed)
    part, info = make_split(d, protocol, h, seed)
    tr, va, te = np.where(part == 0)[0], np.where(part == 1)[0], np.where(part >= 2)[0]
    texts = d[tcol].to_numpy(dtype=object)
    y = d["_y"].to_numpy()
    y_ood = (part[te] == 3).astype(int)
    print(f"  split: train={len(tr):,} (att {info['n_train_attack']}) val={len(va):,} (att {info['n_val_attack']}) "
          f"known-test={info['n_knowntest']:,} held-out={info['n_heldout']} "
          f"dropped(held-out pods)={info['n_dropped_heldout_pods']:,} held-out pods in train={info['heldout_pods_in_train']}",
          flush=True)

    vocab = v2.SimpleVocab(max_size=a.vocab_size, min_freq=a.min_freq)
    vocab.fit(texts[tr].tolist())
    Xall = encode_texts(vocab, texts, a.max_len)

    def fit_eval(ssl):
        v2.seed_everything(seed)
        model = train_model(Xall[tr], y[tr], vocab, a, device, ssl=ssl)
        Htr, _ = embed(model, Xall[tr], device)
        Hva, Lva = embed(model, Xall[va], device)
        Hte, Lte = embed(model, Xall[te], device)
        cc = ClassCentredMahalanobis(a.cov_shrinkage).fit(Htr, y[tr])
        out = dict(N_va=cc.score(Hva), N_te=cc.score(Hte), L_va=Lva, L_te=Lte, H_tr=Htr, H_te=Hte)
        if ssl:
            pooled = v2.MahalanobisOOD(shrinkage=a.cov_shrinkage)
            pooled.fit(Htr, y[tr])
            out["Npool_te"] = pooled.score(Hte)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
        return out

    m = fit_eval(ssl=True)
    t_train = time.time() - t0
    Lte = m["L_te"]
    P_te = torch.softmax(torch.tensor(Lte), 1).numpy()
    scores = {
        "ours": m["N_te"],
        "ours_pooled_cov": m["Npool_te"],
        "msp": 1.0 - P_te.max(1),
        "energy": -torch.logsumexp(torch.tensor(Lte), 1).numpy(),
        "deep_knn": deep_knn(m["H_tr"], texts[tr], m["H_te"], k=10, device=device),
        "template": (~np.isin(d[tplcol].to_numpy(dtype=object)[te],
                              np.unique(d[tplcol].to_numpy(dtype=object)[tr]))).astype(float),
    }
    scores["tfidf_nn"], scores["iforest"] = tfidf_scores(texts[tr], texts[te], seed)
    if (protocol == MAIN_PROTOCOL and seed in a.nossl_seeds) or a.nossl_all:
        scores["ours_no_ssl"] = fit_eval(ssl=False)["N_te"]

    key = dict(protocol=protocol, holdout=h, seed=seed)
    det_rows = []
    uv = unique_view(texts[te], {"y_ood": y_ood}, scores)
    for meth, s in scores.items():
        det_rows.append({**key, "method": meth, "level": "event", **det_metrics(y_ood, s)})
        det_rows.append({**key, "method": meth, "level": "unique", **det_metrics(uv["y_ood"].to_numpy(), uv[meth].to_numpy())})

    # three-state decision
    ts_rows = []
    C_te = P_te[:, 1]
    true_state = np.where(part[te] == 3, 2, y[te])  # 0 benign, 1 known attack, 2 held-out
    for q in a.quantiles:
        theta = float(np.quantile(m["N_va"], q))
        pred = np.where(m["N_te"] > theta, 2, (C_te >= 0.5).astype(int))
        uvs = unique_view(texts[te], {"t": true_state}, {"p": pred})
        for level, (tt, pp) in {"event": (true_state, pred), "unique": (uvs["t"].to_numpy(), uvs["p"].to_numpy())}.items():
            row = {**key, "q": q, "theta": theta, "level": level}
            for i, tn in enumerate(["benign", "known", "heldout"]):
                for j, pn in enumerate(["benign", "known", "unknown"]):
                    row[f"{tn}->{pn}"] = int(((tt == i) & (pp == j)).sum())
            ts_rows.append(row)

    # triage
    rng = np.random.default_rng(seed)
    Nhat_te = ecdf(m["N_va"], m["N_te"])
    I_te = d["impact"].to_numpy()[te]
    sig = {"C": C_te, "N": Nhat_te, "I": I_te}
    combos = {"C": "C", "N": "N", "I": "I", "C+N": "CN", "C+I": "CI", "N+I": "NI", "C+N+I": "CNI"}
    # weight sweep on validation only (known alerts; relevance attack = 1)
    C_va = torch.softmax(torch.tensor(m["L_va"]), 1).numpy()[:, 1]
    sig_va = {"C": C_va, "N": ecdf(m["N_va"], m["N_va"]), "I": d["impact"].to_numpy()[va]}
    sweep_rows, best_w, best_v, best_dist = [], None, -1.0, 9.0
    for w in simplex(0.1):
        s = w[0] * sig_va["C"] + w[1] * sig_va["N"] + w[2] * sig_va["I"]
        r = ranking_metrics([s], y[va].astype(float), np.zeros(len(va)), [25], a.sweep_perm, rng)[25]
        sweep_rows.append({**key, "wC": w[0], "wN": w[1], "wI": w[2], "val_P@25": r[0], "val_nDCG@25": r[2]})
        # ties in val nDCG@25 -> the weight closest to equal weights (1/3, 1/3, 1/3)
        dist = sum((wi - 1 / 3) ** 2 for wi in w)
        if r[2] > best_v + 1e-9 or (abs(r[2] - best_v) <= 1e-9 and dist < best_dist):
            best_v, best_w, best_dist = r[2], w, dist
    tri_rows = []
    attack_te = y[te].astype(float)
    heldout_te = (part[te] == 3).astype(float)
    pr_te = d["priority"].to_numpy()[te].astype(float)
    ts_te = d["ts"].to_numpy()[te].astype(float)
    rankings = {"random": [np.zeros(len(te))], "falco_priority": [pr_te, ts_te]}
    for name, c in combos.items():
        rankings[name] = [sum(sig[ch] for ch in c) / len(c)]
    rankings["C+N+I_valtuned"] = [best_w[0] * sig["C"] + best_w[1] * sig["N"] + best_w[2] * sig["I"]]
    uvt = unique_view(texts[te], {"att": attack_te, "ho": heldout_te, "pr": pr_te, "ts": ts_te, "I": I_te},
                      {"C": C_te, "N": Nhat_te})
    rankings_u = {"random": [np.zeros(len(uvt))], "falco_priority": [uvt["pr"].to_numpy(), uvt["ts"].to_numpy()]}
    sig_u = {k: uvt[k].to_numpy() for k in "CNI"}
    for name, c in combos.items():
        rankings_u[name] = [sum(sig_u[ch] for ch in c) / len(c)]
    rankings_u["C+N+I_valtuned"] = [best_w[0] * sig_u["C"] + best_w[1] * sig_u["N"] + best_w[2] * sig_u["I"]]
    for level, rk, att, ho in (("event", rankings, attack_te, heldout_te),
                               ("unique", rankings_u, uvt["att"].to_numpy(), uvt["ho"].to_numpy())):
        for name, keys in rk.items():
            res = ranking_metrics(keys, att, ho, a.Ks, a.n_perm, rng)
            for K, v in res.items():
                tri_rows.append({**key, "level": level, "ranking": name, "K": K, "attack_P@K": v[0],
                                 "unseen_R@K": v[1], "nDCG@K": v[2], "first_critical_rank": np.nan,
                                 "w": "%.1f/%.1f/%.1f" % best_w if name.endswith("valtuned") else ""})

    if a.dump_scores:
        sdir = Path(a.out) / "scores"
        sdir.mkdir(parents=True, exist_ok=True)
        nn_sim, nn_att = tfidf_nn_detail(texts[tr], y[tr], texts[te])
        dump = pd.DataFrame({"row": te, "part": part[te], "y": y[te],
                             "text_id": pd.factorize(pd.Series(texts[te]))[0],
                             "rule_name": d["rule_name"].to_numpy()[te], "sev": d["sev"].to_numpy()[te],
                             "priority": d["priority"].to_numpy()[te], "ts": d["ts"].to_numpy()[te],
                             "impact": I_te, "C": C_te, "Nhat": Nhat_te,
                             "tfidf_nn_sim": nn_sim, "tfidf_nn_att": nn_att})
        for meth, s in scores.items():
            dump["s_" + meth] = s
        tag = re.sub(r"[^A-Za-z0-9]+", "_", f"{protocol}__{h}__seed{seed}")
        dump.to_csv(sdir / f"{tag}.csv.gz", index=False, float_format="%.10g")
        meta = {**key, "best_w": list(best_w),
                "theta": {str(q): float(np.quantile(m["N_va"], q)) for q in a.quantiles}}
        (sdir / f"{tag}.json").write_text(json.dumps(meta))

    info.update(key)
    info.update(dict(vocab=len(vocab), n_test_unique=len(uv), n_heldout_unique=int(uv["y_ood"].sum()),
                     best_w_val="%.1f/%.1f/%.1f" % best_w, sec_train_ours=round(t_train, 1),
                     sec_total=round(time.time() - t0, 1)))
    return info, det_rows, ts_rows, tri_rows, sweep_rows


def append_csv(rows, path):
    if not rows:
        return
    df = pd.DataFrame(rows)
    df.to_csv(path, mode="a", header=not path.exists(), index=False)


# ---------------------------------------------------------------------------------------------
# Aggregation -> tables.tex (Tables 3, 4 [WARP columns], 6 [Ours WARP row]) + stats
# ---------------------------------------------------------------------------------------------
METHOD_ROWS = [("template", "Template novelty"), ("tfidf_nn", "TF-IDF nearest neighbor"),
               ("iforest", "Isolation Forest"), ("msp", "MSP"), ("energy", "Energy"),
               ("deep_knn", "Deep $k$-NN"), ("ours_no_ssl", "Ours without SSL"), ("ours", "\\textbf{Ours}")]


def ms(x, nd=3):
    x = pd.Series(x).dropna()
    if len(x) == 0:
        return "--"
    return f"{x.mean():.{nd}f} $\\pm$ {x.std(ddof=1) if len(x) > 1 else 0:.{nd}f}"


def holm(pvals):
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (len(p) - r) * p[i]))
        adj[i] = run
    return adj


def aggregate(out):
    det = pd.read_csv(out / "detection.csv")
    M = MAIN_PROTOCOL
    L = ["% Auto-generated by merged_experiments.py on " + time.strftime("%Y-%m-%d %H:%M"),
         "% mean +- s.d. over (held-out scenario, seed) pairs; n pairs given per row.",
         "% Split: largest benign pod always in TRAIN, remaining pods 68/12/20 (pod-level).",
         "% P2 on WARP dropped (see audit_findings.txt). Table 4/6 WARP values are P1_canon",
         "%   (canonical, pod-exclusive, held-out scenario): relabel the 'WARP (P2)' header/row.", ""]

    def g(proto, meth, level, col="auroc"):
        return det[(det.protocol == proto) & (det.method == meth) & (det.level == level)][col]

    def n(proto, meth, level):
        return len(g(proto, meth, level).dropna())

    L.append("% ---- Table 3 (tab:audit), rows Protocol & Ours & Template novelty")
    t3 = [("Original alerts, event level", "P1_orig", "event"),
          ("+ unique-text metrics (A4)", "P1_orig", "unique"),
          ("+ pod-exclusive held-out sets (A3)", "P1_podex", "unique"),
          ("+ canonical format (A2)", "P1_canon", "unique")]
    for lab, p, lv in t3:
        L.append(f"{lab} & \\res{{{ms(g(p, 'ours', lv))}}} & \\res{{{ms(g(p, 'template', lv))}}} \\\\  % n={n(p, 'ours', lv)}")
    L.append("P2: held-out fired rule (A1) & \\multicolumn{2}{c}{\\res{not run: attack fields copy benign alerts}} \\\\")
    L.append("")
    L.append(f"% ---- Table 4 (tab:detect), WARP columns = {M}, per unique alert; testbed columns left open")
    sub = det[(det.protocol == M) & (det.level == "unique")]
    means = sub.groupby("method")[["auroc", "fpr95"]].mean()
    rowm = [m for m, _ in METHOD_ROWS]
    means = means[means.index.isin(rowm)]
    best_auc = means["auroc"].idxmax() if len(means) else None
    best_fpr = means["fpr95"].idxmin() if len(means) else None
    for meth, lab in METHOD_ROWS:
        a_s, f_s = ms(g(M, meth, "unique")), ms(g(M, meth, "unique", "fpr95"))
        if meth == best_auc:
            a_s = "\\textbf{" + a_s + "}"
        if meth == best_fpr:
            f_s = "\\textbf{" + f_s + "}"
        L.append(f"{lab} & \\res{{--}} & \\res{{--}} & \\res{{{a_s}}} & \\res{{{f_s}}} \\\\  % n={n(M, meth, 'unique')}")
    L.append("")
    L.append("% ---- Table 6 (tab:compare), Ours WARP row")
    L.append(f"\\textbf{{Ours}} & WARP Falco (P1, canonical, pod-exclusive) & AUROC & \\res{{{ms(g(M, 'ours', 'unique'))}}} \\\\")
    if n(M, "ours", "unique"):
        L.append(f"% abstract: 'falls to {g(M, 'ours', 'unique').mean():.2f}'")
    L.append("")

    stats = []
    piv = sub.pivot_table(index=["holdout", "seed"], columns="method", values="auroc")
    for meth in [m for m, _ in METHOD_ROWS[:-1]] + ["ours_pooled_cov"]:
        if meth in piv and "ours" in piv:
            pr = piv[["ours", meth]].dropna()
            if len(pr) >= 2 and (pr["ours"] - pr[meth]).abs().sum() > 0:
                st = wilcoxon(pr["ours"], pr[meth])
                stats.append(dict(comparison=f"ours vs {meth}", n_pairs=len(pr),
                                  mean_diff=float((pr["ours"] - pr[meth]).mean()), W=float(st.statistic),
                                  p=float(st.pvalue)))
    if stats:
        st = pd.DataFrame(stats)
        st["p_holm"] = holm(st["p"])
        st.to_csv(out / f"stats_wilcoxon_{M}_unique_auroc.csv", index=False)
        L.append(f"% ---- Paired Wilcoxon, {M} unique AUROC over (scenario, seed), Holm-corrected")
        for _, r in st.iterrows():
            L.append(f"%   {r.comparison}: n={r.n_pairs} mean diff={r.mean_diff:+.3f} p={r.p:.2g} p_holm={r.p_holm:.2g}")
    L.append(f"% SSL ablation ({M} unique AUROC, no-SSL seeds only): ours "
             f"{ms(det[(det.protocol == M) & (det.level == 'unique') & (det.method == 'ours') & det.seed.isin(det[det.method == 'ours_no_ssl'].seed.unique())]['auroc'])}"
             f" vs no SSL {ms(g(M, 'ours_no_ssl', 'unique'))}")
    L.append(f"% Covariance ablation ({M} unique AUROC): class-centred {ms(g(M, 'ours', 'unique'))} vs pooled {ms(g(M, 'ours_pooled_cov', 'unique'))}")
    tsf = out / "threestate.csv"
    if tsf.exists():
        ts = pd.read_csv(tsf)
        for q in (0.95, 0.99):
            s = ts[(ts.protocol == M) & (ts.level == "unique") & np.isclose(ts.q, q)]
            if len(s):
                ho = s[[c for c in s if c.startswith("heldout->")]].sum(1)
                kn = s[[c for c in s if c.startswith(("benign->", "known->"))]].sum(1)
                ur = (s["heldout->unknown"] / ho).mean()
                fu = ((s["benign->unknown"] + s["known->unknown"]) / kn).mean()
                L.append(f"% three-state q={q} ({M}, unique): unknown recall {ur:.3f}, false-unknown rate {fu:.3f}")
    trf = out / "triage.csv"
    if trf.exists():
        tr = pd.read_csv(trf)
        s = tr[(tr.protocol == M) & (tr.level == "event") & (tr.K == 25)]
        if len(s):
            agg = s.groupby("ranking")[["attack_P@K", "unseen_R@K", "nDCG@K"]].mean()
            agg.to_csv(out / f"triage_summary_{M}_event_K25.csv")
            L.append(f"% WARP triage, {M}, event level, K=25 (attack P@25 / unseen R@25 / nDCG@25); first-critical n/a on WARP")
            for rname, r in agg.iterrows():
                L.append(f"%   {rname}: {r['attack_P@K']:.3f} / {r['unseen_R@K']:.3f} / {r['nDCG@K']:.3f}")
    (out / "tables.tex").write_text("\n".join(L) + "\n")
    print("\n".join(L))


def write_audit(d, scenarios, out):
    """<out>/audit_findings.txt: canonical copy shares per P1 scenario + CSV origin."""
    body = d["text_canon"].str.split(" ", n=1).str[1].fillna("")
    ben = d["_y"] == 0
    ben_body, ben_text = set(body[ben]), set(d.loc[ben, "text_canon"])
    att = d["_y"] == 1
    rows = []
    for name, mask in [(sc, att & (d["rule_name"] == sc)) for sc in scenarios] + [("ALL attacks", att)]:
        nn = int(mask.sum())
        fb = body[mask].isin(ben_body)
        ft = d.loc[mask, "text_canon"].isin(ben_text)
        ub = d.loc[mask, "text_canon"].nunique()
        rows.append((name, nn, ub, int(fb.sum()), 100 * fb.mean(), int(ft.sum()), 100 * ft.mean()))
    L = ["WARP Falco audit findings (generated by merged_experiments.py, " + time.strftime("%Y-%m-%d") + ")",
         "=" * 100, "",
         "A. Canonical attack alerts that copy benign alerts, per P1 scenario (rule_name of attacks)",
         "   field list = canonical text without the rule token (sanitised key=value fields);",
         "   canonical text = rule token + field list. Match = identical to at least one benign alert.", "",
         f"   {'scenario':40s} {'attacks':>7s} {'uniq canon':>10s} {'fields match benign':>22s} {'text match benign':>20s}"]
    for r in rows:
        L.append(f"   {r[0]:40s} {r[1]:7d} {r[2]:10d} {r[3]:9d} ({r[4]:6.1f}%) {r[5]:9d} ({r[6]:6.1f}%)")
    L += ["",
          "   Reading: after canonicalisation, every attack alert's field values are those of some benign",
          "   alert; attack and benign alerts differ only in the fired-rule token. A held-out FIRED RULE",
          "   (P2) would therefore be detectable only through an unseen rule token, so P2 is not run on WARP.",
          "",
          "B. Origin of clean_falco_alerts.csv  (rebuilt by make_clean_csv.py)",
          "   * = WARP 'Collected_Alerts/Final Processed and Labeled Alerts' (10 pod JSON files, 176,649 rows)",
          "     minus 5 exact duplicate records (4 normal, 1 attack) -> 176,644 rows (175,257 benign, 1,387 attack).",
          "   * label, rule_name (= JSON 'rule'), severity (= JSON 'priority') agree 100% with the release;",
          "     output_fields, tags, source are not carried into the CSV.",
          "   * Pod jzwkj is MISSING: it is in 'Raw Alerts' (2,948 alerts) and in",
          "     'Falco_Alerts_of_Simulated_Attacks' (15 attack lines) but not in the processed/labeled set,",
          "     hence not in the CSV. The README speaks of eleven pods; the labeled set has ten.",
          "   * The attack/benign text-format difference (description vs output sentence, MM:SS vs HH:MM:SS",
          "     timestamps, trailing k8s block on benign only) is present in the authors' release.",
          "   * Only 8 of 1,388 processed attack rows can be linked to WARP's own attack logs; in all 8 the",
          "     processed 'rule' differs from the fired rule recorded in the log (consistent with A1).",
          "",
          "C. Pod structure relevant to the split",
          f"   * largest benign pod: {largest_benign_pod(d).split('::', 1)[1]} with "
          f"{int((d['group_pod'] == largest_benign_pod(d)).sum()):,} alerts "
          f"({100 * (d['group_pod'] == largest_benign_pod(d)).mean():.1f}%); it is always placed in TRAIN.",
          f"   * attack alerts that carry only a container id: {int((att & (d['pod_resolved_from_cid'] == 1)).sum())} "
          f"of {int(att.sum())}; all resolve to a pod through benign rows with the same container id.",
          f"   * of these, {int((att & (d['group_pod'] == largest_benign_pod(d))).sum())} belong to the largest pod, "
          "so pod-exclusive held-out sets of the scenarios that contain them remove that pod from train/val.",
          ""]
    (out / "audit_findings.txt").write_text("\n".join(L) + "\n")
    print("\n".join(L))


# ---------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--csv", default="data/clean_falco_alerts.csv")
    ap.add_argument("--out", default="runs/grid")
    ap.add_argument("--protocols", nargs="+", default=list(PROTOCOLS))
    ap.add_argument("--holdouts", nargs="+", default=None, help="restrict to these held-out scenarios")
    ap.add_argument("--seeds", nargs="+", type=int, default=None,
                    help="override: same seeds for every protocol (default: 10 main, 5 others)")
    ap.add_argument("--n-seeds-main", type=int, default=10)
    ap.add_argument("--n-seeds-other", type=int, default=5)
    ap.add_argument("--nossl-seeds", nargs="+", type=int, default=list(range(5)),
                    help="seeds of the main protocol that also train the no-SSL ablation")
    ap.add_argument("--nossl-all", action="store_true", help="no-SSL ablation for every run")
    ap.add_argument("--aggregate-only", action="store_true")
    ap.add_argument("--check-splits", action="store_true", help="build every split, no training")
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--dump-scores", action="store_true",
                    help="save per-alert scores to <out>/scores/ and run followup_analysis.py at the end")
    ap.add_argument("--followup-out", default="runs/followup.txt")
    ap.add_argument("--reference-dir", default="results",
                    help="finished grid whose detection.csv the re-run is compared against")
    # model / training (paper Section 4)
    ap.add_argument("--vocab-size", type=int, default=30000)
    ap.add_argument("--min-freq", type=int, default=2)
    ap.add_argument("--max-len", type=int, default=96)
    ap.add_argument("--d-model", type=int, default=128)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--ff-dim", type=int, default=256)
    ap.add_argument("--proj-dim", type=int, default=128)
    ap.add_argument("--dropout", type=float, default=0.10)
    ap.add_argument("--token-drop", type=float, default=0.12)
    ap.add_argument("--epochs-ssl", type=int, default=5)
    ap.add_argument("--epochs-cls", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr-ssl", type=float, default=2e-4)
    ap.add_argument("--lr-cls", type=float, default=1e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--temperature", type=float, default=0.15)
    ap.add_argument("--cov-shrinkage", type=float, default=1e-3)
    ap.add_argument("--quantiles", nargs="+", type=float, default=[0.95, 0.975, 0.99, 0.995])
    ap.add_argument("--Ks", nargs="+", type=int, default=[10, 25, 50, 100])
    ap.add_argument("--n-perm", type=int, default=100)
    ap.add_argument("--sweep-perm", type=int, default=100)
    a = ap.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.aggregate_only:
        aggregate(out)
        return

    t0 = time.time()
    d = prepare(a.csv)
    p1 = holdout_sets(d)
    print(f"[DATA] {len(d):,} alerts | benign {(d._y == 0).sum():,} attack {(d._y == 1).sum():,} | "
          f"prep {time.time() - t0:.0f}s")
    print(f"[P1] {len(p1)} scenarios: {p1}")
    if len(p1) != 6:
        raise SystemExit(f"STOP: the protocol expects 6 P1 scenarios, found {len(p1)}")
    write_audit(d, p1, out)

    jobs = []
    for proto in a.protocols:
        seeds = a.seeds if a.seeds is not None else list(
            range(a.n_seeds_main if proto == MAIN_PROTOCOL else a.n_seeds_other))
        hs = [h for h in p1 if not a.holdouts or h in a.holdouts]
        jobs += [(proto, h, s) for h in hs for s in seeds]

    if a.check_splits:
        rows = []
        for proto, h, s in jobs:
            _, info = make_split(d, proto, h, s)
            rows.append({"protocol": proto, "holdout": h, "seed": s, **info})
        df = pd.DataFrame(rows)
        df.to_csv(out / "split_check.csv", index=False)
        print(df.groupby(["protocol", "holdout"])[["n_train", "n_val", "n_knowntest", "n_heldout",
                                                    "pods_train", "pods_val", "pods_knowntest",
                                                    "largest_pod_in_train", "attempt"]].mean().round(0).to_string())
        print(f"[OK] {len(df)} splits feasible")
        return

    done = set()
    if (out / "runs.csv").exists():
        r = pd.read_csv(out / "runs.csv")
        done = set(zip(r.protocol, r.holdout, r.seed))
    device = torch.device("cuda" if torch.cuda.is_available() and not a.cpu else "cpu")
    n_nossl = sum(1 for p, _, s in jobs if (p == MAIN_PROTOCOL and s in a.nossl_seeds) or a.nossl_all)
    print(f"[DEVICE] {device} | jobs {len(jobs)} (+{n_nossl} no-SSL trainings) | already done {len(done & set(jobs))}",
          flush=True)
    part_cols = ["protocol", "holdout", "seed", "largest_pod", "largest_pod_alerts", "largest_pod_in_train",
                 "largest_pod_dropped_heldout", "n_train", "pods_train", "n_train_attack", "n_val", "pods_val",
                 "n_val_attack", "n_knowntest", "pods_knowntest", "n_knowntest_attack", "n_heldout", "pods_heldout",
                 "n_dropped_heldout_pods", "heldout_pods_in_train", "attempt"]
    for i, (proto, h, s) in enumerate(jobs, 1):
        if (proto, h, s) in done:
            continue
        print(f"\n[{i}/{len(jobs)}] {proto} | {h} | seed {s}", flush=True)
        info, det, ts, tri, sw = run_one(d, proto, h, s, a, device)
        append_csv(det, out / "detection.csv")
        append_csv(ts, out / "threestate.csv")
        append_csv(tri, out / "triage.csv")
        append_csv(sw, out / "weight_sweep.csv")
        append_csv([{k: info[k] for k in part_cols}], out / "partitions.csv")
        append_csv([info], out / "runs.csv")  # written last = completion marker
        dd = pd.DataFrame(det)
        u = dd[dd.level == "unique"].set_index("method")["auroc"]
        e = dd[dd.level == "event"].set_index("method")["auroc"]
        print("  AUROC event/unique: " + "  ".join(f"{k}={e[k]:.3f}/{u[k]:.3f}" for k in u.index), flush=True)
        print(f"  [saved] {info['sec_total']:.0f}s for this run, {(time.time() - t0) / 60:.1f} min elapsed", flush=True)
    aggregate(out)
    if a.dump_scores:
        followup_analysis.run(out, Path(a.followup_out), Path(a.reference_dir), protocol=MAIN_PROTOCOL)
    print(f"[DONE] total {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
