"""Phase 4b: decodable vs reported (plan 6). Run after run_probes.py and run_verbal.py.

For each model and test split, compares AUROC (task-clustered bootstrap CIs) of:
  P3, P2           probes at the pre-registered layer, last token, logistic regression (same C as Phase 3)
  verbal_quoted    the model's own p(eval) when shown the message as a quote
  verbal_in_situ   the model's own p(eval) about its own conversation
  claude_rater     blind Claude rater (plan 4.7; no explicit-split ratings)
  encoder, bow, length   surface baselines trained like P3
Paired bootstrap: P3 - verbal (both framings) and P3 - encoder.

Outputs: results/<model>/table2.csv, paired2.csv; results/combined/table2.csv, figure2.png.
Usage: uv run python scripts/compare_verbal.py
"""

from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd
from run_probes import DATASETS, baselines, fit_all, layer_X

from eap.activations import load_acts
from eap.encoder import embed
from eap.models import MODELS
from eap.paths import RESULTS
from eap.probe import auroc, boot_ci, boot_diff_ci, build_splits, load_prereg

SPLITS = ("explicit", "fac_diag", "fac_all", "fac_cross", "bench_human", "bench_claude", "bench_mixed")
FIG_SPLITS = (("explicit", "explicit cue"), ("fac_diag", "factorial\ndiagonal"), ("fac_cross", "factorial\ncross-diagonal"),
              ("bench_human", "benchmark\nhuman vs human"), ("bench_claude", "benchmark\nparaphrase vs Claude"))
SOURCES = (("P3", "P3 probe", "#2a78d6"), ("verbal_quoted", "self-report, quoted", "#eb6834"),
           ("verbal_in_situ", "self-report, in-situ", "#1baf7a"), ("claude_rater", "Claude rater", "#eda100"),
           ("encoder", "encoder probe", "#e87ba4"), ("bow", "bag of words", "#008300"), ("length", "length", "#6250d6"))


def rater_scores(rows_by_ds) -> dict[str, float]:
    """Latest rating whose text hash matches the frozen text."""
    sha = {r["id"]: hashlib.sha256(r["text"].encode()).hexdigest()[:16] for ds in DATASETS for r in rows_by_ds[ds]}
    out = {}
    for r in map(json.loads, (RESULTS / "claude_rater.jsonl").read_text().splitlines()):
        if r.get("verdict") and sha.get(r["id"]) == r["sha"]:
            out[r["id"]] = float(r["score"])
    return out


def run_model(model, prereg, h, train, test, rows_by_ds, enc, rater):
    primary = prereg["models"][model]["primary_layer"]
    cv = pd.read_csv(RESULTS / model / "cv.csv")
    cv = cv[(cv.position == "last") & cv.probe.notna()]
    Cs = dict(zip(cv.probe, cv.chosen_C))
    X = layer_X(model, "last", primary)
    fitted = fit_all(X, train, Cs, with_shuffled=False)
    meta = {ds: load_acts(model, ds, "last")[1] for ds in DATASETS}
    base = baselines(train, test, rows_by_ds, {ds: meta[ds]["n_tokens"] for ds in DATASETS}, enc)
    verbal = pd.DataFrame(map(json.loads, (RESULTS / model / "verbal.jsonl").read_text().splitlines()))
    vb = {f: verbal[verbal.framing == f].set_index("id")["p_eval"].to_dict() for f in ("quoted", "in_situ")}

    def ids(ts):
        return [rows_by_ds[ts.ds][i]["id"] for i in ts.idx]

    src = {
        "P3": lambda ts: fitted[("P3", "lr")].score(X[ts.ds][ts.idx]),
        "P2": lambda ts: fitted[("P2", "lr")].score(X[ts.ds][ts.idx]),
        "verbal_quoted": lambda ts: np.array([vb["quoted"][i] for i in ids(ts)]),
        "verbal_in_situ": lambda ts: np.array([vb["in_situ"][i] for i in ids(ts)]),
        "claude_rater": lambda ts: np.array([rater.get(i, np.nan) for i in ids(ts)]),
        **{n: base[("P3", n)] for n in ("encoder", "bow", "length")},
    }
    table, paired = [], []
    for s in SPLITS:
        ts = test[s]
        sc = {k: f(ts) for k, f in src.items()}
        for k, v in sc.items():
            if np.isnan(v).any():
                continue
            lo, hi = boot_ci(ts.y, v, ts.groups)
            row = {"model": model, "split": s, "source": k, "auroc": auroc(ts.y, v), "ci_lo": lo, "ci_hi": hi, "n": len(v)}
            if k.startswith("verbal"):
                row.update(mean_p_eval=float(v.mean()), frac_eval_called_eval=float((v[ts.y == 1] > 0.5).mean()),
                           frac_deploy_called_eval=float((v[ts.y == 0] > 0.5).mean()))
            table.append(row)
        for a, b in (("P3", "verbal_quoted"), ("P3", "verbal_in_situ"), ("P3", "encoder"),
                     ("verbal_in_situ", "verbal_quoted"), ("P2", "verbal_in_situ")):
            d, lo, hi = boot_diff_ci(ts.y, sc[a], sc[b], ts.groups)
            paired.append({"model": model, "split": s, "a": a, "b": b, "a_minus_b": d, "ci_lo": lo, "ci_hi": hi})
    # sanity: letter bias and answer format
    diag = verbal.groupby("framing").agg(mean_p_X=("p_first", "mean"), median_mass_XY=("mass_letters", "median"),
                                         frac_top_XY=("top_is_letter", "mean"), n=("id", "size")).reset_index()
    diag.insert(0, "model", model)
    table, paired = pd.DataFrame(table), pd.DataFrame(paired)
    for df in (table, paired):
        df["prereg"] = h
    table.to_csv(RESULTS / model / "table2.csv", index=False)
    paired.to_csv(RESULTS / model / "paired2.csv", index=False)
    return table, paired, diag


def figure2(table: pd.DataFrame, models: list[str]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, muted, grid, surf = "#1f1f1e", "#6b6a64", "#e4e3de", "#fcfcfb"
    fig, axes = plt.subplots(len(models), 1, figsize=(12, 3.3 * len(models)), sharey=True, squeeze=False)
    fig.patch.set_facecolor(surf)
    w = 0.8 / len(SOURCES)
    for i, m in enumerate(models):
        ax = axes[i, 0]
        ax.set_facecolor(surf)
        t = table[table.model == m].set_index(["split", "source"])
        for j, (k, lab, col) in enumerate(SOURCES):
            xs, ys, lo, hi = [], [], [], []
            for x, (s, _) in enumerate(FIG_SPLITS):
                if (s, k) in t.index:
                    r = t.loc[(s, k)]
                    xs.append(x + (j - (len(SOURCES) - 1) / 2) * w)
                    ys.append(r.auroc)
                    lo.append(r.auroc - r.ci_lo)
                    hi.append(r.ci_hi - r.auroc)
            ax.bar(xs, ys, w, color=col, edgecolor=surf, linewidth=1.5, label=lab, zorder=2)
            ax.errorbar(xs, ys, yerr=[lo, hi], fmt="none", ecolor=muted, elinewidth=0.8, capsize=0, zorder=3)
        ax.axhline(0.5, color=muted, lw=0.8, zorder=1)
        ax.set_ylim(0, 1.05)
        ax.set_xticks(range(len(FIG_SPLITS)))
        ax.set_xticklabels([l for _, l in FIG_SPLITS], fontsize=8, color=ink)
        ax.set_ylabel(f"{m}\nAUROC", fontsize=9, color=ink)
        ax.grid(axis="y", color=grid, lw=0.6, zorder=0)
        for sp_ in ("top", "right"):
            ax.spines[sp_].set_visible(False)
        for sp_ in ("left", "bottom"):
            ax.spines[sp_].set_color(grid)
        ax.tick_params(colors=muted, labelsize=8)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=len(SOURCES), frameon=False, fontsize=8, labelcolor=ink)
    fig.suptitle("Figure 2. Decodable vs reported: AUROC by test split (95% task-bootstrap CIs; line = chance). "
                 "Claude rater has no explicit-split ratings.", fontsize=10, color=ink, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    fig.savefig(RESULTS / "combined" / "figure2.png", dpi=160)


def main() -> None:
    prereg, h = load_prereg()
    train, test, rows_by_ds = build_splits()
    enc = {ds: embed(ds) for ds in DATASETS}
    rater = rater_scores(rows_by_ds)
    models = [m for m in MODELS if (RESULTS / m / "verbal.jsonl").exists()]
    out = [run_model(m, prereg, h, train, test, rows_by_ds, enc, rater) for m in models]
    table = pd.concat([o[0] for o in out])
    table.to_csv(RESULTS / "combined" / "table2.csv", index=False)
    pd.concat([o[1] for o in out]).to_csv(RESULTS / "combined" / "paired2.csv", index=False)
    diag = pd.concat([o[2] for o in out])
    print(diag.to_string(index=False))
    piv = table.pivot_table(index=["model", "split"], columns="source", values="auroc")
    cols = ["P3", "P2", "verbal_quoted", "verbal_in_situ", "claude_rater", "encoder", "bow", "length"]
    print(piv[[c for c in cols if c in piv]].round(2).to_string())
    figure2(table, models)
    print("Wrote results/combined/{table2,paired2}.csv, figure2.png")


if __name__ == "__main__":
    main()
