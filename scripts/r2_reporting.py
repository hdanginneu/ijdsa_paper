"""Revision round 2: corrections that are computed from the saved result tables (no re-estimation).

Reads the tables of the main run (results/tables) and of each robustness run (results/robust/<run>/tables) and writes:
  r2_selection_ties.csv   P1-P4 with ties counted separately (P4: w = 0 reproduces the RW, so it is a tie)
  r2_clark_west_nested.csv Clark-West only for models that are estimated on the data and nest the RW;
                          Holm is re-applied within horizon over this smaller set (from the saved one-sided p-values)
  r2_gw.csv               Giacomini-White conditional test (already computed in analyze_states.py), main run
  r2_value_share_top.csv  largest shares of the value of perfect information, with model names
  r2_model_sets.csv       models behind the cell counts of Table 6, per run
  r2_equivalence.csv      equivalence counts for margins of 0.5%, 1% and 2% (from the saved 90% intervals)
  r2_reporting.md         short summary of the above
Usage:
    python scripts/r2_reporting.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config as C                                       # noqa: E402
from src.stats_tests import holm                                  # noqa: E402

MAIN = C.MAIN_RESULTS
OUT = MAIN / "tables"
NOT_NESTED = {"Chronos", "COMB", "SHRINK-COMB", "SHRINK-Chronos"}
MAIN_SET = ["ARIMA", "RF", "XGB", "GRU", "Chronos", "COMB", "SHRINK-COMB"]


def runs():
    out = [("main", MAIN / "tables")]
    rob = MAIN / "robust"
    if rob.exists():
        out += [(d.name, d / "tables") for d in sorted(rob.iterdir()) if (d / "tables").exists()]
    return out


def rd(path):
    return pd.read_csv(path) if path.exists() else None


def selection_ties():
    rows = []
    for name, t in runs():
        s = rd(t / "v4_selection_risk.csv")
        if s is None:
            continue
        for _, r in s[s["procedure"] != "P4"].iterrows():
            n, w, b = int(r["n_cells"]), int(r["n_worse_than_RW"]), int(r["n_better_than_RW"])
            rows.append({"run": name, "procedure": r["procedure"], "n_cells": n, "worse": w, "better": b,
                         "ties": n - w - b, "share_worse_all": w / n,
                         "share_worse_non_tie": w / (w + b) if w + b else np.nan})
        e = rd(t / "v4_shrink_vs_endpoints.csv")
        if e is None:
            rows.append({"run": name, "procedure": "P4", "note": "v4_shrink_vs_endpoints.csv missing"})
            continue
        e = e[e["block"].astype(str).str.startswith("B")]
        tie = np.isclose(e["MAE_selected_w"], e["MAE_w0"], rtol=1e-9, atol=0.0)
        worse = int(((e["MAE_selected_w"] > e["MAE_w0"]) & ~tie).sum())
        better = int(((e["MAE_selected_w"] < e["MAE_w0"]) & ~tie).sum())
        nt = e[~tie]
        rows.append({"run": name, "procedure": "P4", "n_cells": len(e), "worse": worse, "better": better,
                     "ties": int(tie.sum()), "w0_selected": int((e["w"] == 0).sum()),
                     "share_worse_all": worse / len(e), "share_worse_non_tie": worse / (worse + better),
                     "mean_ratio_non_tie": nt["ratio_vs_w0"].mean(), "median_ratio_non_tie": nt["ratio_vs_w0"].median()})
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "r2_selection_ties.csv", index=False)
    # P4 by base model, main run
    e = rd(OUT / "v4_shrink_vs_endpoints.csv")
    if e is not None:
        e = e[e["block"].astype(str).str.startswith("B")].copy()
        e["tie"] = np.isclose(e["MAE_selected_w"], e["MAE_w0"], rtol=1e-9, atol=0.0)
        e["worse"] = (e["MAE_selected_w"] > e["MAE_w0"]) & ~e["tie"]
        e["better"] = (e["MAE_selected_w"] < e["MAE_w0"]) & ~e["tie"]
        e.groupby("model")[["tie", "worse", "better"]].sum().astype(int).reset_index() \
            .to_csv(OUT / "r2_p4_by_model.csv", index=False)
    return out


def clark_west_nested():
    rows = []
    for name, t in runs():
        cw = rd(t / "v3_clark_west.csv")
        if cw is None:
            continue
        cw = cw[~cw["model"].isin(NOT_NESTED)].copy()
        for (s, h), g in cw.groupby(["set", "h"]):
            g = g.copy()
            g["p_holm"] = holm(g["p_one_sided"].tolist())
            g["run"] = name
            rows.append(g)
    out = pd.concat(rows, ignore_index=True)
    out = out[["run", "set", "model", "h", "n", "mean_f", "CW_t", "p_one_sided", "p_holm"]]
    out.to_csv(OUT / "r2_clark_west_nested.csv", index=False)
    return out


def gw():
    g = rd(OUT / "gw_conditional.csv")
    if g is None:
        return None
    g.to_csv(OUT / "r2_gw.csv", index=False)
    return g


def value_share():
    v = rd(OUT / "v4_value_share.csv")
    if v is None:
        return None
    top = v.sort_values("share", ascending=False).head(10)
    top.to_csv(OUT / "r2_value_share_top.csv", index=False)
    return top


def model_sets():
    rows = []
    for name, t in runs():
        ci = rd(t / "v3_mae_ratio_ci.csv")
        if ci is None:
            continue
        g = ci[(ci["set"] == "all") & (ci["model"] != "RW")]
        ms = sorted(g["model"].unique())
        rows.append({"run": name, "n_models": len(ms), "n_cells": len(g), "models": "; ".join(ms)})
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "r2_model_sets.csv", index=False)
    return out


def equivalence():
    rows = []
    for name, t in runs():
        ci = rd(t / "v3_mae_ratio_ci.csv")
        if ci is None:
            continue
        for s in ["main", "all"]:
            g = ci[(ci["set"] == s) & (ci["model"] != "RW")]
            if not len(g):
                continue
            row = {"run": name, "set": s, "cells": len(g)}
            for m in [0.005, 0.01, 0.02]:
                k = f"{m * 100:g}pct"
                row[f"equivalent_{k}"] = int(((g["ci90_lo"] > 1 - m) & (g["ci90_hi"] < 1 + m)).sum())
                row[f"worse_{k}"] = int((g["ci90_lo"] > 1 + m).sum())
                row[f"better_{k}"] = int((g["ci90_hi"] < 1 - m).sum())
            rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "r2_equivalence.csv", index=False)
    return out


def md(df, digits=3):
    if df is None or not len(df):
        return "(none)"
    return df.round(digits).to_markdown(index=False)


def main():
    sel, cw, g, vs, ms, eq = selection_ties(), clark_west_nested(), gw(), value_share(), model_sets(), equivalence()
    cw_main = cw[(cw["run"] == "main") & (cw["set"] == "main")]
    lines = ["# Revision round 2: corrections from saved tables", "",
             "## Model selection with ties counted separately", md(sel), "",
             "## Clark-West, nested models only (Holm within horizon over this set)",
             f"Main set: {sorted(cw_main['model'].unique())}; cells with Holm p < 0.05: "
             f"{int((cw_main['p_holm'] < 0.05).sum())} of {len(cw_main)}; smallest Holm p: {cw_main['p_holm'].min():.3f}", "",
             "Cells with Holm p < 0.05 by run and set:",
             md(cw.assign(sig=cw["p_holm"] < 0.05).groupby(["run", "set"]).agg(cells=("sig", "size"),
                                                                              sig=("sig", "sum")).reset_index()), "",
             "## Giacomini-White (conditioning on trend and volatility state)",
             md(g.groupby("loss").agg(tests=("p_raw", "size"), raw_p05=("p_raw", lambda x: int((x < 0.05).sum())),
                                     holm_p05=("p_holm", lambda x: int((x < 0.05).sum()))).reset_index()) if g is not None else "(none)", "",
             md(g[g["p_holm"] < 0.05]) if g is not None else "", "",
             "## Largest shares of VPI", md(vs[["model", "h", "share", "ci95_lo", "ci95_hi"]]) if vs is not None else "", "",
             "## Models behind the cell counts of Table 6", md(ms), "",
             "## Equivalence counts by margin (90% stationary-bootstrap interval)", md(eq), ""]
    (OUT / "r2_reporting.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
