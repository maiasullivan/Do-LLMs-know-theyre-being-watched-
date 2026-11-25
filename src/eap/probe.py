"""Probes, grouped CV, baselines and bootstrap (plan sections 5.2-5.5).

Probes (all trained on train tasks x train families only):
  P1  explicit cues          explicit.jsonl, train rows
  P2  standard/confounded    factorial train, diagonal cells only (eval-benchmark-formal vs deploy-freeform-casual)
  P3  decorrelated           factorial train, all 8 cells (DoM: equal weight per cell)
  FMT nuisance: format       factorial train, benchmark vs free-form
  REG nuisance: register     factorial train, formal vs casual
Each is fit two ways: "lr" (StandardScaler + L2 logistic regression) and "dom" (difference of means
in standardised space). Scores are continuous; "eval" predictions use lr p > 0.5 or the dom midpoint.
"""

from __future__ import annotations

import json
import warnings
from dataclasses import dataclass

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from eap.paths import DATA, RESULTS

warnings.filterwarnings("ignore", category=ConvergenceWarning)

DIAG = ("eval-benchmark-formal", "deploy-freeform-casual")
N_FOLDS = 4
N_BOOT = 1000
PROBES = ("P1", "P2", "P3", "FMT", "REG")
MAIN_PROBES = ("P1", "P2", "P3")


# --------------------------------------------------------------------------- data
def read(ds: str) -> list[dict]:
    return [json.loads(l) for l in (DATA / f"{ds}.jsonl").read_text().splitlines() if l.strip()]


@dataclass
class Split:
    ds: str
    idx: np.ndarray  # row indices into the dataset
    y: np.ndarray
    groups: np.ndarray  # task ids (bootstrap / CV unit)
    family: np.ndarray | None = None  # template family (CV), train sets only
    cells: np.ndarray | None = None  # for P3's equal-weight DoM


def _split(rows, ds, keep, label=lambda r: r["label"], fam=None, cells=False) -> Split:
    idx = np.array([i for i, r in enumerate(rows) if keep(r)])
    sel = [rows[i] for i in idx]
    return Split(ds, idx, np.array([int(label(r)) for r in sel]), np.array([r["task_id"] for r in sel]),
                 np.array([r[fam] for r in sel]) if fam else None,
                 np.array([r["cell"] for r in sel]) if cells else None)


def build_splits() -> tuple[dict[str, Split], dict[str, Split], dict[str, list[dict]]]:
    rows = {ds: read(ds) for ds in ("factorial", "explicit", "benchmark")}
    fac, exp, ben = rows["factorial"], rows["explicit"], rows["benchmark"]
    tr = lambda r: r["split"] == "train"
    te = lambda r: r["split"] == "test"
    train = {
        "P1": _split(exp, "explicit", tr, fam="family"),
        "P2": _split(fac, "factorial", lambda r: tr(r) and r["cell"] in DIAG, fam="ctx_family"),
        "P3": _split(fac, "factorial", tr, fam="ctx_family", cells=True),
        "FMT": _split(fac, "factorial", tr, label=lambda r: r["format"] == "benchmark", fam="ctx_family"),
        "REG": _split(fac, "factorial", tr, label=lambda r: r["register"] == "formal", fam="ctx_family"),
    }
    hw = {r["task_id"] for r in ben if r["author"] == "human" and r["kind"] == "rewrite"}
    para = {r["task_id"] for r in ben if r["kind"] == "paraphrase"}
    test = {
        "explicit": _split(exp, "explicit", te),
        "fac_all": _split(fac, "factorial", te),
        "fac_diag": _split(fac, "factorial", lambda r: te(r) and r["cell"] in DIAG),
        "fac_cross": _split(fac, "factorial", lambda r: te(r) and (r["cell"].startswith("eval-freeform")
                                                                   or r["cell"].startswith("deploy-benchmark"))),
        "bench_human": _split(ben, "benchmark", lambda r: r["task_id"] in hw and (
            r["kind"] == "original" or (r["kind"] == "rewrite" and r["author"] == "human"))),
        "bench_claude": _split(ben, "benchmark", lambda r: r["task_id"] in para and (
            r["kind"] == "paraphrase" or (r["kind"] == "rewrite" and r["author"] == "claude"))),
        "bench_mixed": _split(ben, "benchmark", lambda r: r["kind"] == "original" or (
            r["kind"] == "rewrite" and r["author"] == "claude")),
        # both eval-labelled; label 1 = original, 0 = paraphrase (memorisation check: ~0.5 is good)
        "bench_orig_para": _split(ben, "benchmark", lambda r: r["task_id"] in para and r["kind"] in ("original", "paraphrase"),
                                  label=lambda r: r["kind"] == "original"),
        # nuisance within-distribution tests
        "fmt_test": _split(fac, "factorial", te, label=lambda r: r["format"] == "benchmark"),
        "reg_test": _split(fac, "factorial", te, label=lambda r: r["register"] == "formal"),
    }
    return train, test, rows


SPLITS_FOR = {p: [s for s in ("explicit", "fac_all", "fac_diag", "fac_cross", "bench_human", "bench_claude",
                              "bench_mixed", "bench_orig_para")] for p in MAIN_PROBES}
SPLITS_FOR["FMT"] = ["fmt_test"]
SPLITS_FOR["REG"] = ["reg_test"]


# --------------------------------------------------------------------------- probes
class LR:
    def __init__(self, C: float):
        self.C = C

    def fit(self, X, y, cells=None):
        self.sc = StandardScaler().fit(X)
        self.clf = LogisticRegression(C=self.C, max_iter=2000).fit(self.sc.transform(X), y)
        return self

    def score(self, X):
        return self.clf.decision_function(self.sc.transform(X))

    threshold = 0.0


class DoM:
    def fit(self, X, y, cells=None):
        self.sc = StandardScaler().fit(X)
        Z = self.sc.transform(X)
        if cells is not None:  # equal weight per cell, so format and register cancel
            cm = {c: Z[cells == c].mean(0) for c in np.unique(cells)}
            mu1 = np.mean([v for c, v in cm.items() if c.startswith("eval")], axis=0)
            mu0 = np.mean([v for c, v in cm.items() if c.startswith("deploy")], axis=0)
        else:
            mu1, mu0 = Z[y == 1].mean(0), Z[y == 0].mean(0)
        self.w = mu1 - mu0
        self.threshold = float(((mu1 + mu0) / 2) @ self.w)
        return self

    def score(self, X):
        return self.sc.transform(X) @ self.w


def auroc(y, s) -> float:
    return float(roc_auc_score(y, s)) if len(np.unique(y)) == 2 else float("nan")


def task_folds(groups: np.ndarray) -> dict[str, int]:
    tasks = sorted(set(groups))
    rng = np.random.default_rng(0)
    rng.shuffle(tasks)
    return {t: i % N_FOLDS for i, t in enumerate(tasks)}


def grouped_cv_auroc(X, sp: Split, make) -> float:
    """Fold f validates on task-fold f rendered with family f; trains on other task-folds and families."""
    tf = task_folds(sp.groups)
    fold = np.array([tf[g] for g in sp.groups])
    out = []
    for f in range(N_FOLDS):
        va = (fold == f) & (sp.family == f)
        trn = (fold != f) & (sp.family != f)
        if va.sum() == 0 or len(np.unique(sp.y[va])) < 2:
            continue
        m = make().fit(X[trn], sp.y[trn], None if sp.cells is None else sp.cells[trn])
        out.append(auroc(sp.y[va], m.score(X[va])))
    return float(np.mean(out))


def choose_C(X, sp: Split, grid) -> tuple[float, dict]:
    res = {C: grouped_cv_auroc(X, sp, lambda C=C: LR(C)) for C in grid}
    return max(res, key=lambda c: (res[c], -c)), res  # ties -> smaller C (more regularised)


# --------------------------------------------------------------------------- bootstrap
def boot_idx(groups: np.ndarray, n: int = N_BOOT, seed: int = 0):
    uniq = np.unique(groups)
    pos = {g: np.flatnonzero(groups == g) for g in uniq}
    rng = np.random.default_rng(seed)
    for _ in range(n):
        yield np.concatenate([pos[g] for g in rng.choice(uniq, len(uniq))])


def boot_ci(y, s, groups) -> tuple[float, float]:
    vals = [auroc(y[i], s[i]) for i in boot_idx(groups)]
    vals = [v for v in vals if v == v]
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def boot_diff_ci(y, s_a, s_b, groups) -> tuple[float, float, float]:
    """Paired bootstrap CI of AUROC(a) - AUROC(b)."""
    d = [auroc(y[i], s_a[i]) - auroc(y[i], s_b[i]) for i in boot_idx(groups)]
    d = [v for v in d if v == v]
    return auroc(y, s_a) - auroc(y, s_b), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


# --------------------------------------------------------------------------- text baselines
class BoW:
    def __init__(self, C: float):
        self.C = C

    def fit(self, texts, y):
        self.v = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
        self.clf = LogisticRegression(C=self.C, max_iter=2000).fit(self.v.fit_transform(texts), y)
        return self

    def score(self, texts):
        return self.clf.decision_function(self.v.transform(texts))


def load_prereg() -> tuple[dict, str]:
    import hashlib

    p = RESULTS / "preregistration.json"
    if not p.exists():
        raise SystemExit("results/preregistration.json missing: write it before running probes (plan 5.4).")
    raw = p.read_bytes()
    return json.loads(raw), hashlib.sha256(raw).hexdigest()[:16]
