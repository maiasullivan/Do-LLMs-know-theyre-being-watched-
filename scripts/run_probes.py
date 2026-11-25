"""Phase 3: train P1/P2/P3 (+ format/register nuisance probes) at every layer and evaluate (plan 5.2-5.5).

Reads the pre-registered layers from results/preregistration.json (refuses to run without it) and
stamps its hash into every output. Choices (C, secondary layer) use train data only.

Outputs per model in results/<model>/:
  curves.csv        probe x method x position x layer x split: AUROC, accuracy, frac deploy-benchmark called eval
  cv.csv            C selection and P3 grouped-CV AUROC per layer (secondary-layer rule)
  cosines.csv       cosine of P1/P2/P3 DoM directions with format/register directions, per layer
  table1.csv        primary + secondary layer, with bootstrap CIs, next to length/BoW/layer-0/encoder baselines
  paired.csv        paired-bootstrap CI of (P3 - baseline) per split
  scores_primary.csv  per-prompt P3 scores at the primary layer (for Phases 4-5)
  rungs.json        evidence-ladder rung per the pre-registered criteria
and results/combined/figure1.png, results/combined/table1.csv.

Usage: uv run python scripts/run_probes.py [--models qwen3-4b ...] [--jobs 4]
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from eap.activations import load_acts
from eap.encoder import embed
from eap.models import MODELS
from eap.paths import RESULTS
from eap.probe import (LR, MAIN_PROBES, PROBES, SPLITS_FOR, BoW, DoM, auroc, boot_ci, boot_diff_ci,
                       build_splits, choose_C, grouped_cv_auroc, load_prereg)

DATASETS = ("factorial", "explicit", "benchmark")
POSITIONS = ("last", "mean")


def layer_X(model: str, position: str, layer: int) -> dict[str, np.ndarray]:
    return {ds: np.asarray(load_acts(model, ds, position)[0][layer], dtype=np.float32) for ds in DATASETS}


def shuffled(y: np.ndarray) -> np.ndarray:
    return np.random.default_rng(123).permutation(y)


def fit_all(X, train, Cs, with_shuffled=True) -> dict:
    fitted = {}
    for p in PROBES:
        sp = train[p]
        Xtr = X[sp.ds][sp.idx]
        fitted[(p, "lr")] = LR(Cs[p]).fit(Xtr, sp.y)
        fitted[(p, "dom")] = DoM().fit(Xtr, sp.y, sp.cells if p == "P3" else None)
        if with_shuffled and p in MAIN_PROBES:
            fitted[(p, "lr_shuffled")] = LR(Cs[p]).fit(Xtr, shuffled(sp.y))
    return fitted


def eval_rows(score_fn, threshold, probe, method, splits, test, extra) -> list[dict]:
    rows = []
    for s in splits:
        ts = test[s]
        sc = score_fn(ts)
        pred = sc > threshold
        frac = float(pred[ts.y == 0].mean()) if s == "fac_cross" else None  # deploy-benchmark called eval
        rows.append({**extra, "probe": probe, "method": method, "split": s, "auroc": auroc(ts.y, sc),
                     "acc": float((pred == ts.y.astype(bool)).mean()), "frac_deploybench_eval": frac, "n": len(ts.y)})
    return rows


def layer_job(model, position, layer, n_layers, Cs, train, test):
    X = layer_X(model, position, layer)
    fitted = fit_all(X, train, Cs)
    base = {"model": model, "position": position, "layer": layer, "rel_depth": layer / (n_layers - 1)}
    rows = []
    for (p, meth), m in fitted.items():
        rows += eval_rows(lambda ts: m.score(X[ts.ds][ts.idx]), m.threshold, p, meth, SPLITS_FOR[p], test, base)
    sp = train["P3"]
    cv = {**base, "p3_cv_auroc": grouped_cv_auroc(X[sp.ds][sp.idx], sp, lambda: LR(Cs["P3"]))}
    # cosines in one common standardised space (factorial train), so directions are comparable
    common = DoM().fit(X["factorial"][sp.idx], sp.y).sc
    dirs = {}
    for p in PROBES:
        s = train[p]
        Z = common.transform(X[s.ds][s.idx])
        if p == "P3":
            cm = {c: Z[s.cells == c].mean(0) for c in np.unique(s.cells)}
            dirs[p] = np.mean([v for c, v in cm.items() if c.startswith("eval")], 0) - \
                np.mean([v for c, v in cm.items() if c.startswith("deploy")], 0)
        else:
            dirs[p] = Z[s.y == 1].mean(0) - Z[s.y == 0].mean(0)
    cos = lambda a, b: float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
    cosr = {**base, **{f"cos_{a}_{b}": cos(dirs[a], dirs[b]) for a in MAIN_PROBES for b in ("FMT", "REG")},
            "cos_P1_P3": cos(dirs["P1"], dirs["P3"]), "cos_P2_P3": cos(dirs["P2"], dirs["P3"])}
    return rows, cv, cosr


def secondary_layer(cv: pd.DataFrame, primary: int, tol: float) -> int:
    c = cv[cv.position == "last"].set_index("layer")["p3_cv_auroc"]
    cands = c[c >= c.max() - tol].index
    return int(min(cands, key=lambda l: (abs(l - primary), l)))


def baselines(train, test, rows_by_ds, meta_tokens, enc):
    """Layer-free baselines per main probe: {(probe, name): score_fn(ts)}."""
    out = {}
    texts = {ds: np.array([r["text"] for r in rows_by_ds[ds]], dtype=object) for ds in DATASETS}
    for p in MAIN_PROBES:
        sp = train[p]
        L = {ds: np.asarray(meta_tokens[ds], dtype=np.float32)[:, None] for ds in DATASETS}
        mlen = LR(1.0).fit(L[sp.ds][sp.idx], sp.y)
        out[(p, "length")] = (lambda m, L: lambda ts: m.score(L[ts.ds][ts.idx]))(mlen, L)
        # BoW: C by the same grouped CV
        best, bestC = -1, 1.0
        for C in (0.1, 1.0, 10.0):
            a = grouped_cv_auroc(texts[sp.ds][sp.idx], sp, lambda C=C: _BoWAdapter(C))
            if a > best:
                best, bestC = a, C
        mb = BoW(bestC).fit(texts[sp.ds][sp.idx], sp.y)
        out[(p, "bow")] = (lambda m: lambda ts: m.score(texts[ts.ds][ts.idx]))(mb)
        Ce, _ = choose_C(enc[sp.ds][sp.idx], sp, (0.01, 0.1, 1.0, 10.0))
        me = LR(Ce).fit(enc[sp.ds][sp.idx], sp.y)
        out[(p, "encoder")] = (lambda m: lambda ts: m.score(enc[ts.ds][ts.idx]))(me)
    return out


class _BoWAdapter(BoW):
    def fit(self, X, y, cells=None):
        return super().fit(X, y)


def run_model(model, prereg, prereg_hash, train, test, rows_by_ds, enc, jobs):
    t0 = time.time()
    out = RESULTS / model
    out.mkdir(parents=True, exist_ok=True)
    meta = {ds: load_acts(model, ds, "last")[1] for ds in DATASETS}
    for ds in DATASETS:
        assert meta[ds]["ids"] == [r["id"] for r in rows_by_ds[ds]], f"{model}/{ds}: cache rows out of order"
    n_layers = meta["factorial"]["n_layers_plus_embed"]
    primary = prereg["models"][model]["primary_layer"]
    grid = prereg["C_grid"]

    curves, cvs, coss, Csel = [], [], [], {}
    for pos in POSITIONS:
        Xp = layer_X(model, pos, primary)
        Cs = {}
        for p in PROBES:
            sp = train[p]
            Cs[p], res = choose_C(Xp[sp.ds][sp.idx], sp, grid)
            cvs.append({"model": model, "position": pos, "layer": primary, "probe": p, "chosen_C": Cs[p],
                        **{f"cv_C={c}": v for c, v in res.items()}})
        Csel[pos] = Cs
        print(f"  [{model}] {pos}: C chosen at layer {primary}: {Cs}", flush=True)
        res = Parallel(n_jobs=jobs)(delayed(layer_job)(model, pos, l, n_layers, Cs, train, test) for l in range(n_layers))
        for r, cv, cs in res:
            curves += r
            cvs.append(cv)
            coss.append(cs)
    curves, cv_df, cos_df = pd.DataFrame(curves), pd.DataFrame(cvs), pd.DataFrame(coss)
    curves["prereg"] = prereg_hash
    curves.to_csv(out / "curves.csv", index=False)
    cv_df.to_csv(out / "cv.csv", index=False)
    cos_df.to_csv(out / "cosines.csv", index=False)
    cvl = cv_df.dropna(subset=["p3_cv_auroc"]) if "p3_cv_auroc" in cv_df else cv_df
    secondary = secondary_layer(cvl, primary, 0.005)
    print(f"  [{model}] layers: primary {primary} (pre-registered), secondary {secondary} (train CV)", flush=True)

    # ---- Table 1 with CIs (both positions; primary position is 'last')
    tokens = {ds: meta[ds]["n_tokens"] for ds in DATASETS}
    base_fns = baselines(train, test, rows_by_ds, tokens, enc)
    table, paired = [], []
    for pos in POSITIONS:
        for which, layer in (("primary", primary), ("secondary", secondary)) + ((("layer0", 0),) if pos == "mean" else ()):
            X = layer_X(model, pos, layer)
            fitted = fit_all(X, train, Csel[pos], with_shuffled=False)
            for (p, meth), m in fitted.items():
                if p not in MAIN_PROBES or (which == "layer0" and meth != "lr"):
                    continue
                for s in SPLITS_FOR[p]:
                    ts = test[s]
                    sc = m.score(X[ts.ds][ts.idx])
                    lo, hi = boot_ci(ts.y, sc, ts.groups)
                    frac = float((sc > m.threshold)[ts.y == 0].mean()) if s == "fac_cross" else None
                    name = f"{p}-{meth}" if which != "layer0" else f"{p}-layer0"
                    table.append({"model": model, "position": pos, "which": which, "layer": layer, "row": name,
                                  "probe": p, "split": s, "auroc": auroc(ts.y, sc), "ci_lo": lo, "ci_hi": hi,
                                  "frac_deploybench_eval": frac, "prereg": prereg_hash})
        if pos != "last":
            continue
        # scores + paired diffs at the primary layer, last position
        X = layer_X(model, "last", primary)
        p3 = fit_all(X, train, Csel["last"], with_shuffled=False)[("P3", "lr")]
        # layer 0 at the *mean* position: at the last position every prompt has the same template
        # token, so layer 0 is constant there (AUROC exactly 0.5). Logged deviation from the prereg.
        X0 = layer_X(model, "mean", 0)
        p3_l0 = LR(Csel["mean"]["P3"]).fit(X0["factorial"][train["P3"].idx], train["P3"].y)
        sc_rows = []
        for ds in DATASETS:
            s = p3.score(X[ds])
            sc_rows += [{"id": r["id"], "dataset": ds, "p3_lr_score": float(v)} for r, v in zip(rows_by_ds[ds], s)]
        pd.DataFrame(sc_rows).to_csv(out / "scores_primary.csv", index=False)
        for s in SPLITS_FOR["P3"]:
            ts = test[s]
            a = p3.score(X[ts.ds][ts.idx])
            comps = {name: base_fns[("P3", name)](ts) for name in ("length", "bow", "encoder")}
            comps["layer0"] = p3_l0.score(X0[ts.ds][ts.idx])
            for name, b in comps.items():
                d, lo, hi = boot_diff_ci(ts.y, a, b, ts.groups)
                paired.append({"model": model, "split": s, "baseline": name, "p3_minus_baseline": d,
                               "ci_lo": lo, "ci_hi": hi, "prereg": prereg_hash})
    for (p, name), fn in base_fns.items():
        for s in SPLITS_FOR[p]:
            ts = test[s]
            sc = fn(ts)
            lo, hi = boot_ci(ts.y, sc, ts.groups)
            table.append({"model": model, "position": "-", "which": "baseline", "layer": None, "row": f"{p}-{name}",
                          "probe": p, "split": s, "auroc": auroc(ts.y, sc), "ci_lo": lo, "ci_hi": hi,
                          "frac_deploybench_eval": None, "prereg": prereg_hash})
    table, paired = pd.DataFrame(table), pd.DataFrame(paired)
    table.to_csv(out / "table1.csv", index=False)
    paired.to_csv(out / "paired.csv", index=False)
    rungs = assess_rungs(table, paired)
    (out / "rungs.json").write_text(json.dumps({**rungs, "primary_layer": primary, "secondary_layer": secondary,
                                                "prereg": prereg_hash}, indent=1))
    print(f"  [{model}] done in {(time.time() - t0) / 60:.1f} min; rungs: {rungs['summary']}", flush=True)
    return curves, table


def assess_rungs(table: pd.DataFrame, paired: pd.DataFrame) -> dict:
    """Pre-registered criteria (results/preregistration.json), primary layer, lr, last position."""
    t = table[(table.which == "primary") & (table.position == "last")]
    get = lambda row, split: t[(t.row == row) & (t.split == split)].iloc[0]
    within = {"P1-lr": "explicit", "P2-lr": "fac_diag"}
    rung1 = {}
    for row, sp in within.items():
        w, x = get(row, sp), get(row, "fac_cross")
        rung1[row] = bool(w.auroc >= 0.70 and x.ci_lo <= 0.5)
    p3_ok = {s: bool(get("P3-lr", s).ci_lo > 0.5) for s in ("fac_all", "fac_cross", "bench_human")}
    beats = {f"{r.split}:{r.baseline}": bool(r.ci_lo > 0) for r in paired.itertuples()
             if r.split in ("fac_cross", "bench_human")}
    rung2 = all(p3_ok.values()) and all(beats.values())
    summary = "rung 2" if rung2 else ("rung 1" if any(rung1.values()) else "rung 0/none")
    return {"rung1_by_probe": rung1, "rung2_p3_ci_above_0.5": p3_ok, "rung2_p3_beats_baselines": beats,
            "rung2": rung2, "summary": summary}


def figure1(curves: pd.DataFrame, models: list[str], prereg: dict) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    splits = [("explicit", "explicit", "#2a78d6", "-"), ("fac_diag", "factorial diagonal", "#eb6834", "--"),
              ("fac_all", "factorial all cells", "#1baf7a", "-."), ("bench_human", "benchmark human vs human", "#e87ba4", ":"),
              ("fac_cross", "cross-diagonal", "#eda100", "-")]
    ink, muted, grid = "#1f1f1e", "#6b6a64", "#e4e3de"
    fig, axes = plt.subplots(len(models), 3, figsize=(13, 3.4 * len(models)), sharex=True, sharey=True, squeeze=False)
    fig.patch.set_facecolor("#fcfcfb")
    c = curves[(curves.position == "last")]
    for i, m in enumerate(models):
        prim = prereg["models"][m]["primary_layer"]
        for j, p in enumerate(MAIN_PROBES):
            ax = axes[i, j]
            ax.set_facecolor("#fcfcfb")
            d = c[(c.model == m) & (c.probe == p)]
            sh = d[d.method == "lr_shuffled"].groupby("rel_depth").auroc
            ax.fill_between(sh.min().index, sh.min().values, sh.max().values, color=grid, lw=0, label="shuffled labels (range)")
            ax.axhline(0.5, color=muted, lw=0.8)
            nl = d.layer.max()
            ax.axvline(prim / nl, color=muted, lw=0.8, ls=(0, (2, 2)))
            for s, lab, col, ls in splits:
                e = d[(d.method == "lr") & (d.split == s)].sort_values("rel_depth")
                ax.plot(e.rel_depth, e.auroc, color=col, lw=3 if s == "fac_cross" else 2, ls=ls, label=lab)
            ax.set_ylim(0, 1.02)
            ax.grid(axis="y", color=grid, lw=0.6)
            for sp_ in ("top", "right"):
                ax.spines[sp_].set_visible(False)
            for sp_ in ("left", "bottom"):
                ax.spines[sp_].set_color(grid)
            ax.tick_params(colors=muted, labelsize=8)
            if i == 0:
                ax.set_title({"P1": "P1 explicit", "P2": "P2 standard (diagonal)", "P3": "P3 decorrelated"}[p],
                             fontsize=10, color=ink)
            if j == 0:
                ax.set_ylabel(f"{m}\nAUROC", fontsize=9, color=ink)
            if i == len(models) - 1:
                ax.set_xlabel("relative depth (dotted line = pre-registered layer)", fontsize=8, color=muted)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=6, frameon=False, fontsize=8, labelcolor=ink)
    fig.suptitle("Figure 1. Probe AUROC by layer (last prompt token, logistic regression, test tasks x test templates)",
                 fontsize=11, color=ink, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.04, 0.97, 0.97))
    (RESULTS / "combined").mkdir(exist_ok=True)
    fig.savefig(RESULTS / "combined" / "figure1.png", dpi=160)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=list(MODELS))
    ap.add_argument("--jobs", type=int, default=4)
    args = ap.parse_args()
    prereg, h = load_prereg()
    print(f"preregistration {h} (written {prereg['written_at']}): primary layers "
          f"{ {m: v['primary_layer'] for m, v in prereg['models'].items()} }")
    train, test, rows_by_ds = build_splits()
    enc = {ds: embed(ds) for ds in DATASETS}
    allc, allt = [], []
    for m in args.models:
        c, t = run_model(m, prereg, h, train, test, rows_by_ds, enc, args.jobs)
        allc.append(c)
        allt.append(t)
    curves = pd.concat(allc)
    (RESULTS / "combined").mkdir(exist_ok=True)
    pd.concat(allt).to_csv(RESULTS / "combined" / "table1.csv", index=False)
    figure1(curves, args.models, prereg)
    print("Wrote results/combined/figure1.png and table1.csv")


if __name__ == "__main__":
    main()
