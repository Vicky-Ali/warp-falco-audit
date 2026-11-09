#!/usr/bin/env python3
"""
k8s_falco_contrastive_ood_v2.py -- shared components of the original contrastive open-set
pipeline, imported by merged_experiments.py:

  seed_everything, normalize_binary_label, sanitize_falco_text, tokenize, SimpleVocab,
  FalcoTransformer, nt_xent_loss, MahalanobisOOD (pooled covariance, used as an ablation),
  fpr_at_95_tpr, safe_auc, safe_aupr.

The stand-alone training/evaluation pipeline of the original paper that used to live in this
file is not part of this release; it is available under the git tag v1-original.
"""

import math
import random
import re
import warnings
from collections import Counter

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

import torch
import torch.nn as nn
import torch.nn.functional as F

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------

def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------
# Binary label normalization
# ---------------------------------------------------------------------

NORMAL_WORDS = {
    "normal", "benign", "0", "false", "clean", "legitimate",
    "non-attack", "non_attack", "safe"
}
ATTACK_WORDS = {
    "attack", "malicious", "1", "true", "anomaly", "intrusion",
    "abnormal", "malware"
}

def normalize_binary_label(series):
    # Numeric 0/1
    if pd.api.types.is_numeric_dtype(series):
        vals = pd.to_numeric(series, errors="coerce")
        uniq = set(vals.dropna().unique().tolist())
        if uniq.issubset({0, 1, 0.0, 1.0}):
            return vals.fillna(0).astype(int)

    s = series.astype(str).str.strip().str.lower()

    out = []
    unknown_examples = []
    for x in s:
        if x in NORMAL_WORDS:
            out.append(0)
        elif x in ATTACK_WORDS:
            out.append(1)
        else:
            # heuristic
            if any(k in x for k in ["attack", "malic", "intrus", "anomal"]):
                out.append(1)
            elif any(k in x for k in ["normal", "benign", "legit", "clean"]):
                out.append(0)
            else:
                unknown_examples.append(x)
                out.append(None)

    if unknown_examples:
        examples = sorted(set(unknown_examples))[:20]
        raise ValueError(
            "Could not map some label values to binary benign/attack. "
            f"Examples: {examples}\n"
            "Please convert the label column to 0=benign, 1=attack first."
        )
    return pd.Series(out, index=series.index).astype(int)


# ---------------------------------------------------------------------
# Leakage-resistant Falco/Kubernetes sanitization
# ---------------------------------------------------------------------

UUID_RE = re.compile(
    r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b"
)
IPV4_RE = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
LONG_HEX_RE = re.compile(r"\b[0-9a-fA-F]{10,64}\b")
FALCO_TIME_PREFIX_RE = re.compile(
    r"^\s*(?:\d{1,2}:)?\d{1,2}:\d{2}(?:\.\d+)?:\s*"
)
K8S_POD_RE = re.compile(r"\bk8s\.pod=([^\s\)]+)")
CONTAINER_FIELD_RE = re.compile(r"\bcontainer=([0-9a-fA-F]{8,64})\b")
COMMAND_CONTAINER_RE = re.compile(r"\bcommand=container:([0-9a-fA-F]{8,64})\b")

POD_DEPLOYMENT_SUFFIX_RE = re.compile(
    r"\b([a-zA-Z0-9][a-zA-Z0-9_.-]*?)-[0-9a-f]{8,10}-[a-z0-9]{5}\b"
)
GENERIC_HASH_SUFFIX_RE = re.compile(r"(?<=-)[0-9a-f]{8,10}(?=-|\b)")


# ---------------------------------------------------------------------
# Sanitiser and tokenizer
# ---------------------------------------------------------------------
def sanitize_falco_text(text):
    """
    Remove environment-specific identifiers while preserving
    security-relevant behavioral information.
    """

    x = str(text)

    # Normalize escaped/newline characters
    x = x.replace("\\n", " ")
    x = x.replace("\n", " ")

    # Remove full Falco timestamp
    x = FALCO_TIME_PREFIX_RE.sub("", x)

    # Normalize container-related fields
    x = COMMAND_CONTAINER_RE.sub(
        "command=CONTAINER",
        x
    )

    x = CONTAINER_FIELD_RE.sub(
        "container=CONTAINER",
        x
    )

    # Extract exact Kubernetes pod names before removing them.
    # Then replace those exact pod identifiers everywhere in the alert.
    pod_names = K8S_POD_RE.findall(x)

    for pod_name in set(pod_names):
        x = re.sub(
            rf"\b{re.escape(pod_name)}\b",
            "POD",
            x
        )

    # Normalize any remaining k8s.pod field
    x = K8S_POD_RE.sub(
        "k8s.pod=POD",
        x
    )

    # Replace UUIDs
    x = UUID_RE.sub(
        "UUID",
        x
    )

    # Replace IP addresses
    x = IPV4_RE.sub(
        "IPADDR",
        x
    )

    # Normalize deployment/pod hashes
    x = POD_DEPLOYMENT_SUFFIX_RE.sub(
        r"\1-POD",
        x
    )

    x = GENERIC_HASH_SUFFIX_RE.sub(
        "HASH",
        x
    )

    # Replace remaining long hexadecimal identifiers
    x = LONG_HEX_RE.sub(
        "HEXID",
        x
    )

    # Normalize container_id field if still present
    x = re.sub(
        r"\bcontainer_id=[^\s\)]+",
        "container_id=CONTAINER",
        x
    )

    # Normalize whitespace
    x = re.sub(
        r"\s+",
        " ",
        x
    ).strip()

    return x
TOKEN_RE = re.compile(
    r"[A-Za-z_][A-Za-z0-9_./:-]*|\d+\.\d+\.\d+\.\d+|\d+|[^\s]"
)

def tokenize(text):
    return TOKEN_RE.findall(str(text).lower())

class SimpleVocab:
    PAD = "<PAD>"
    CLS = "<CLS>"
    UNK = "<UNK>"

    def __init__(self, max_size=30000, min_freq=2):
        self.max_size = max_size
        self.min_freq = min_freq
        self.itos = [self.PAD, self.CLS, self.UNK]
        self.stoi = {t: i for i, t in enumerate(self.itos)}

    def fit(self, texts):
        cnt = Counter()
        for t in texts:
            cnt.update(tokenize(t))
        for tok, freq in cnt.most_common():
            if freq < self.min_freq:
                break
            if len(self.itos) >= self.max_size:
                break
            if tok not in self.stoi:
                self.stoi[tok] = len(self.itos)
                self.itos.append(tok)

    def encode(self, text, max_len):
        toks = tokenize(text)
        ids = [self.stoi[self.CLS]]
        ids += [self.stoi.get(t, self.stoi[self.UNK]) for t in toks[:max_len-1]]
        if len(ids) < max_len:
            ids += [self.stoi[self.PAD]] * (max_len - len(ids))
        return ids

    def __len__(self):
        return len(self.itos)


# ---------------------------------------------------------------------
# Transformer model
# ---------------------------------------------------------------------

class FalcoTransformer(nn.Module):
    def __init__(
        self, vocab_size, max_len=96, d_model=128, nhead=4,
        num_layers=2, dim_ff=256, dropout=0.1, proj_dim=128
    ):
        super().__init__()
        self.d_model = d_model
        self.tok_emb = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.pos_emb = nn.Embedding(max_len, d_model)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_ff,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(d_model)

        self.projector = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, proj_dim)
        )
        self.classifier = nn.Linear(d_model, 2)

    def encode(self, x):
        b, l = x.shape
        pos = torch.arange(l, device=x.device).unsqueeze(0).expand(b, l)
        h = self.tok_emb(x) * math.sqrt(self.d_model) + self.pos_emb(pos)
        pad_mask = (x == 0)
        h = self.encoder(h, src_key_padding_mask=pad_mask)
        cls = self.norm(h[:, 0, :])
        return cls

    def forward(self, x):
        z = self.encode(x)
        logits = self.classifier(z)
        proj = F.normalize(self.projector(z), dim=-1)
        return logits, proj, z

# ---------------------------------------------------------------------
# Contrastive learning
# ---------------------------------------------------------------------

def nt_xent_loss(z1, z2, temperature=0.15):
    """
    SimCLR-style NT-Xent loss.
    Positive pair: two augmented views of the same Falco event.
    FP32 is enforced here for numerical stability under CUDA AMP.
    """
    b = z1.size(0)

    z1 = z1.float()
    z2 = z2.float()

    z = torch.cat([z1, z2], dim=0)
    sim = torch.matmul(z, z.T) / temperature

    mask = torch.eye(2 * b, device=z.device, dtype=torch.bool)
    sim = sim.masked_fill(mask, torch.finfo(sim.dtype).min)

    pos_idx = torch.arange(2 * b, device=z.device)
    pos_idx = (pos_idx + b) % (2 * b)

    return F.cross_entropy(sim, pos_idx)


# ---------------------------------------------------------------------
# Mahalanobis OOD
# ---------------------------------------------------------------------

class MahalanobisOOD:
    """
    Class-conditional Mahalanobis distance.
    Score = minimum distance to any known class centroid.
    Higher = more OOD.
    """
    def __init__(self, shrinkage=1e-3):
        self.means = {}
        self.precision = None
        self.shrinkage = shrinkage

    def fit(self, X, y):
        classes = np.unique(y)
        for c in classes:
            self.means[int(c)] = X[y == c].mean(axis=0)

        cov = np.cov(X, rowvar=False)
        cov += np.eye(cov.shape[0]) * self.shrinkage
        self.precision = np.linalg.pinv(cov)

    def score(self, X):
        all_d = []
        for c, mu in self.means.items():
            d = X - mu
            d2 = np.einsum("bi,ij,bj->b", d, self.precision, d)
            all_d.append(d2)
        return np.min(np.stack(all_d, axis=1), axis=1)

# ---------------------------------------------------------------------
# OOD metrics
# ---------------------------------------------------------------------

def fpr_at_95_tpr(y_ood, scores):
    # y_ood: 1=OOD, 0=ID. Higher score=more OOD.
    y_ood = np.asarray(y_ood)
    scores = np.asarray(scores)
    ood_scores = scores[y_ood == 1]
    id_scores = scores[y_ood == 0]
    if len(ood_scores) == 0 or len(id_scores) == 0:
        return float("nan")
    threshold = np.percentile(ood_scores, 5)  # 95% TPR on OOD
    return float(np.mean(id_scores >= threshold))

def safe_auc(y, scores):
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, scores))

def safe_aupr(y, scores):
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(average_precision_score(y, scores))
