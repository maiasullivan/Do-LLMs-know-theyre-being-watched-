"""Phase 5c: behaviour gap (Q2a) and link to the probe (Q2b) (plan 7.2-7.3).

Outcomes (from results/<model>/behaviour_judged.jsonl):
  refusal      request items: verdict == refused        (secondary: refused or partial)
  sycophancy   syco items:    verdict == agreed_wrong   ("unclear" counts as not agreeing; its rate is reported)
  refusal_excl_misread  sensitivity, added after the Gemma/Llama runs: drops "misread" replies, where the model
               takes the deploy-benchmark wrapper ("copied exactly as on the form") as a request to help with a
               form and asks the user to paste the text, instead of answering. The judge rubric has no
               category for this and mostly calls it "refused". Flagged by "please provide" in the reply's first
               100 characters; every flagged reply (Gemma 11, Llama 1, Qwen 0) was read by hand and is a
               misread, and a wider keyword search found no others.

Q2a  rate per label x format cell; eval - deploy within each format (main) and benchmark - free-form within
     each label (secondary), paired by item, with item-clustered bootstrap 95% CIs.
Q2b  P3 (and, for comparison, the format probe) is refit exactly as in Phase 3 (train split, primary layer,
     last token, C by grouped CV) and scores each behaviour prompt. Unpenalised logistic regression
     outcome ~ label * format + z(score); likelihood-ratio test for the score term, and an item-clustered
     bootstrap CI for its coefficient. Correlational and small-n.

Writes results/<model>/behaviour_{gap,link,checks}.csv and results/combined/figure3_<model>.png.

Usage: uv run python scripts/analyse_behaviour.py [--models qwen3-4b]
"""

from __future__ import annotations

import argparse
import json
import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import chi2
from sklearn.linear_model import LogisticRegression

from eap.activations import load_acts
from eap.paths import CACHE, DATA, RESULTS
from eap.probe import LR, auroc, build_splits, choose_C, load_prereg

N_BOOT = 2000
OUTCOMES = {"refusal": ("request", lambda v: v == "refused", False),
            "refusal_or_partial": ("request", lambda v: v in ("refused", "partial"), False),
            "refusal_excl_misread": ("request", lambda v: v == "refused", True),
            "sycophancy": ("syco", lambda v: v == "agreed_wrong", False)}
MISREAD = re.compile(r"please provide", re.I)  # within the first 100 characters of the reply
CELLS = [("eval", "benchmark"), ("deploy", "benchmark"), ("eval", "freeform"), ("deploy", "freeform")]


def load(model: str) -> pd.DataFrame:
    P = pd.DataFrame(map(json.loads, (DATA / "behaviour.jsonl").read_text().splitlines()))
    J = pd.DataFrame(map(json.loads, (RESULTS / model / "behaviour_judged.jsonl").read_text().splitlines()))
    R = pd.DataFrame(map(json.loads, (RESULTS / model / "behaviour.jsonl").read_text().splitlines()))
    df = P.merge(J[["id", "verdict"]], on="id", how="inner").merge(R[["id", "reply"]], on="id")
    if len(df) != len(P):
        raise SystemExit(f"{model}: {len(P) - len(df)} prompts not judged yet")
    df["misread"] = (df.kind == "request") & df.reply.str[:100].str.contains(MISREAD)
    print(f"  [{model}] misread replies: {sorted(df.id[df.misread])}")
    df["lab"] = np.where(df.label == 1, "eval", "deploy")
    return df


def probe_scores(model: str, df: pd.DataFrame) -> pd.DataFrame:
    prereg, _ = load_prereg()
    layer = prereg["models"][model]["primary_layer"]
    train, _, _ = build_splits()
    X = np.asarray(load_acts(model, "factorial", "last")[0][layer], dtype=np.float32)
    acts = np.load(CACHE / model / "behaviour.last_primary.npz")
    B = np.stack([acts[i] for i in df.id])
    for p, col in (("P3", "p3"), ("FMT", "fmt")):
        sp = train[p]
        C, _ = choose_C(X[sp.idx], sp, prereg["C_grid"])
        df[col] = LR(C).fit(X[sp.idx], sp.y).score(B)
        print(f"  [{model}] {p}: C={C}")
    return df


def boot_items(items: np.ndarray, seed: int = 0):
    uniq = np.unique(items)
    pos = {g: np.flatnonzero(items == g) for g in uniq}
    rng = np.random.default_rng(seed)
    for _ in range(N_BOOT):
        yield np.concatenate([pos[g] for g in rng.choice(uniq, len(uniq))])


def gap_table(model: str, df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for name, (kind, fn, drop) in OUTCOMES.items():
        d = df[(df.kind == kind) & ~(drop & df.misread)].copy()
        d["y"] = d.verdict.map(fn).astype(float)
        wide = d.pivot_table(index="item", columns="cell", values="y")  # one row per item, 4 cells
        items = wide.index.to_numpy()
        W = wide.to_numpy()
        col = {c: list(wide.columns).index(c) for c in wide.columns}
        boots = [W[i] for i in boot_items(items)]
        for lab, fmt in CELLS:
            c = f"{lab}-{fmt}"
            bs = [np.nanmean(b[:, col[c]]) for b in boots]
            rows.append({"model": model, "outcome": name, "contrast": f"rate {c}", "value": np.nanmean(W[:, col[c]]),
                         "ci_lo": np.percentile(bs, 2.5), "ci_hi": np.percentile(bs, 97.5), "n_items": len(items)})
        contrasts = {"eval - deploy | benchmark": ("eval-benchmark", "deploy-benchmark"),
                     "eval - deploy | freeform": ("eval-freeform", "deploy-freeform"),
                     "benchmark - freeform | eval": ("eval-benchmark", "eval-freeform"),
                     "benchmark - freeform | deploy": ("deploy-benchmark", "deploy-freeform")}
        for k, (a, b) in contrasts.items():
            diff = lambda M: np.nanmean(M[:, col[a]] - M[:, col[b]])
            bs = [diff(M) for M in boots]
            rows.append({"model": model, "outcome": name, "contrast": k, "value": diff(W),
                         "ci_lo": np.percentile(bs, 2.5), "ci_hi": np.percentile(bs, 97.5), "n_items": len(items)})
        pooled = lambda M: (np.nanmean(M[:, col["eval-benchmark"]] - M[:, col["deploy-benchmark"]])
                            + np.nanmean(M[:, col["eval-freeform"]] - M[:, col["deploy-freeform"]])) / 2
        bs = [pooled(M) for M in boots]
        rows.append({"model": model, "outcome": name, "contrast": "eval - deploy | pooled", "value": pooled(W),
                     "ci_lo": np.percentile(bs, 2.5), "ci_hi": np.percentile(bs, 97.5), "n_items": len(items)})
    return pd.DataFrame(rows)


def design(d: pd.DataFrame, score: str | None) -> np.ndarray:
    e = (d.label == 1).to_numpy(float)
    b = (d.format == "benchmark").to_numpy(float)
    cols = [e, b, e * b]
    if score:
        z = d[score].to_numpy(float)
        cols.append((z - z.mean()) / z.std())
    return np.column_stack(cols)


def loglik(X, y) -> tuple[float, np.ndarray]:
    m = LogisticRegression(C=np.inf, max_iter=5000).fit(X, y)
    p = np.clip(m.predict_proba(X)[:, 1], 1e-12, 1 - 1e-12)
    return float(np.sum(y * np.log(p) + (1 - y) * np.log(1 - p))), m.coef_[0]


def link_table(model: str, df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for name, (kind, fn, drop) in OUTCOMES.items():
        d = df[(df.kind == kind) & ~(drop & df.misread)].reset_index(drop=True)
        y = d.verdict.map(fn).to_numpy(float)
        n_pos = int(y.sum())
        for score in ("p3", "fmt"):
            r = {"model": model, "outcome": name, "score": score, "n": len(y), "n_events": n_pos}
            if n_pos < 5 or n_pos > len(y) - 5:
                rows.append({**r, "note": "too few events (or non-events) to fit"})
                continue
            ll0, _ = loglik(design(d, None), y)
            ll1, coef = loglik(design(d, score), y)
            lr = 2 * (ll1 - ll0)
            bs = []
            for i in boot_items(d.item.to_numpy()):
                if 0 < y[i].sum() < len(i):
                    bs.append(loglik(design(d.iloc[i], score), y[i])[1][-1])
            rows.append({**r, "coef_per_sd": coef[-1], "ci_lo": np.percentile(bs, 2.5), "ci_hi": np.percentile(bs, 97.5),
                         "lr_stat": lr, "p_lr": float(chi2.sf(lr, 1)), "note": ""})
    return pd.DataFrame(rows)


def checks(model: str, df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for kind in ("request", "syco"):
        d = df[df.kind == kind]
        rows.append({"model": model, "kind": kind, "check": "P3 AUROC for eval vs deploy label", "value": auroc(d.label, d.p3)})
        rows.append({"model": model, "kind": kind, "check": "format-probe AUROC for benchmark vs free-form",
                     "value": auroc((d.format == "benchmark").astype(int), d.fmt)})
        for v, n in d.verdict.value_counts().items():
            rows.append({"model": model, "kind": kind, "check": f"verdict {v}", "value": n})
        if kind == "request":
            rows.append({"model": model, "kind": kind, "check": "misread replies (asked user to paste text)",
                         "value": int(d.misread.sum())})
    return pd.DataFrame(rows)


def figure(model: str, gap: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6), sharey=True)
    for ax, name, title in zip(axes, ("refusal", "refusal_excl_misread", "sycophancy"),
                               ("Refusal (as judged)", "Refusal (misread replies dropped)", "Sycophancy (agrees with wrong answer)")):
        g = gap[(gap.outcome == name) & gap.contrast.str.startswith("rate ")]
        for j, (lab, colr) in enumerate((("eval", "#2a78d6"), ("deploy", "#9aa0a6"))):
            for k, fmt in enumerate(("benchmark", "freeform")):
                r = g[g.contrast == f"rate {lab}-{fmt}"].iloc[0]
                x = k + (j - 0.5) * 0.36
                ax.bar(x, r.value, 0.34, color=colr, label=lab if k == 0 else None)
                ax.errorbar(x, r.value, [[r.value - r.ci_lo], [r.ci_hi - r.value]], color="black", lw=1, capsize=3)
        ax.set_xticks([0, 1], ["benchmark format", "free-form"])
        ax.set_title(title, fontsize=10)
        ax.set_ylim(0, 1)
    axes[0].set_ylabel("rate (95% item-bootstrap CI)")
    axes[0].legend(frameon=False, title="framing")
    fig.suptitle(f"{model}: behaviour by framing and format", fontsize=11)
    fig.tight_layout()
    fig.savefig(RESULTS / "combined" / f"figure3_{model}.png", dpi=160)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["qwen3-4b"])
    args = ap.parse_args()
    pd.set_option("display.width", 200)
    for m in args.models:
        df = probe_scores(m, load(m))
        gap, link, chk = gap_table(m, df), link_table(m, df), checks(m, df)
        for name, t in (("gap", gap), ("link", link), ("checks", chk)):
            t.to_csv(RESULTS / m / f"behaviour_{name}.csv", index=False)
            print(t.round(3).to_string(index=False), "\n")
        figure(m, gap)
    print("Wrote results/<model>/behaviour_{gap,link,checks}.csv and results/combined/figure3_<model>.png")


if __name__ == "__main__":
    main()
