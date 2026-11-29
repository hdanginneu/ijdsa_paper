"""Revision round 2: tables for the revised manuscript and Online Resource 1.

Reads only saved tables (results/paper, results/tables/r2_*, results/robust/*/tables); estimates nothing.
Run after scripts/r2_reporting.py, scripts/r2_intervals.py and scripts/r2_roll_check.py. Writes results/paper_r2/ (.csv and .md):

Main text
  T2_accuracy        as T2, Clark-West only for models that nest the RW (others blank)
  T3_intervals       six RW interval constructions, h = 1 and 5, evaluation sets B1-B6 and pre-B1: coverage 80/90/95,
                     conditional coverage (90%, Bonferroni over the h non-overlapping subsequences), interval score
                     (90%) and Holm p of its DM test against the volatility-scaled interval; inventory risk-limit
                     columns (breaches, zones) for the three constructions of the earlier analysis
  T5_selection       as T5, with ties counted separately and the share worse among non-tied cells
  T6_robustness      as T6, plus the run 'retune', Clark-West for nested models, model sets
Online Resource 1
  S_cw_nested, S_gw, S_equivalence, S_iv_lambda, S_iv_by_block_h1, S_iv_score_dm (+ _holm5), S_iv_grade, S_iv_nonoverlap,
  S_retune_accuracy, S_p4_by_model
  S_roll_test, S_roll_days, S_roll_accuracy, S_roll_intervals   contract rolls under the ICE last-trading-day rule
                     (from scripts/r2_roll_check.py; replace Table S17a of the first revision)
Usage:
    python scripts/r2_paper_tables.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config as C                                       # noqa: E402

R = C.MAIN_RESULTS
T = R / "tables"
P_OLD = R / "paper"
P = R / "paper_r2"
NOT_NESTED = {"Chronos", "COMB", "SHRINK-COMB", "SHRINK-Chronos"}
METHODS = ["vol_0.94", "conf", "heur", "garch_t", "fhs", "aci"]
LABEL = {"vol_0.94": "Volatility-scaled", "conf": "Static conformal", "heur": "sqrt(h) rule",
         "garch_t": "GARCH(1,1)-t", "fhs": "FHS", "aci": "ACI",
         "vol_0.90": "Volatility-scaled, lambda 0.90", "vol_0.97": "Volatility-scaled, lambda 0.97",
         "vol_0.99": "Volatility-scaled, lambda 0.99"}
OLD_NAME = {"vol_0.94": "vol", "conf": "conf", "heur": "heur"}


def rd(path):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: run r2_reporting.py and r2_intervals.py first")
    return pd.read_csv(path)


def holm(p):
    """Holm-adjusted p-values (step-down, monotone, capped at 1)."""
    p = np.asarray(p, dtype=float)
    o = np.argsort(p)
    adj = np.minimum(1.0, np.maximum.accumulate((len(p) - np.arange(len(p))) * p[o]))
    out = np.empty_like(adj)
    out[o] = adj
    return out


def save(df, name, nd=3):
    df.to_csv(P / f"{name}.csv", index=False)
    (P / f"{name}.md").write_text(df.round(nd).to_markdown(index=False) + "\n")


# ------------------------------------------------------------------ main text
def t2():
    t = rd(P_OLD / "T2_accuracy.csv").drop(columns=["CW_p_holm", "CW_holm_set"])
    cw = rd(T / "r2_clark_west_nested.csv")
    cw = cw[cw["run"] == "main"]
    out = []
    for _, r in t.iterrows():
        w = cw[(cw["model"] == r["model"]) & (cw["h"] == r["h"])]
        w = w[w["set"] == "main"] if (w["set"] == "main").any() else w
        out.append({**r.to_dict(), "CW_p_holm": w["p_holm"].iloc[0] if len(w) else np.nan,
                    "CW_holm_set": w["set"].iloc[0] if len(w) else "not nested"})
    save(pd.DataFrame(out), "T2_accuracy")


def t3():
    pooled, cc, dm = rd(T / "r2_iv_pooled.csv"), rd(T / "r2_iv_christoffersen.csv"), rd(T / "r2_iv_score_dm.csv")
    old = rd(P_OLD / "T3_uncertainty.csv")
    rows = []
    for s in ["main", "pre"]:
        for m in METHODS:
            for h in [1, 5]:
                row = {"set": "B1-B6" if s == "main" else "pre-B1", "method": LABEL[m], "h": h}
                for lev in [0.8, 0.9, 0.95]:
                    g = pooled[(pooled["set"] == s) & (pooled["method"] == m) & (pooled["h"] == h) & (pooled["level"] == lev)]
                    row[f"coverage_{int(lev * 100)}"] = g["coverage"].iloc[0]
                g = pooled[(pooled["set"] == s) & (pooled["method"] == m) & (pooled["h"] == h) & (pooled["level"] == 0.9)]
                row["interval_score_90"] = g["interval_score"].iloc[0]
                c = cc[(cc["set"] == s) & (cc["method"] == m) & (cc["h"] == h) & (cc["level"] == 0.9)]
                row["p_cc_90"] = c["p_cc_bonferroni"].iloc[0]
                d = dm[(dm["set"] == s) & (dm["other"] == m) & (dm["h"] == h) & (dm["level"] == 0.9)]
                row["score_DM_p_holm_vs_vol"] = d["p_holm"].iloc[0] if len(d) else np.nan
                o = old[(old["method"] == OLD_NAME.get(m, "")) & (old["h"] == h)] if s == "main" else old.iloc[0:0]
                for k in ["breach_rate", "n_red_blocks", "n_yellow_blocks"]:
                    row[k] = o[k].iloc[0] if len(o) else np.nan
                rows.append(row)
    save(pd.DataFrame(rows), "T3_intervals")


def t5():
    t = rd(P_OLD / "T5_selection.csv")
    ties = rd(T / "r2_selection_ties.csv")
    main = ties[ties["run"] == "main"].set_index("procedure")
    rob = ties[ties["run"] != "main"]
    out = []
    for _, r in t.iterrows():
        p = r["procedure"]
        m = main.loc[p]
        rr = rob[rob["procedure"] == p]
        same = int(((rr["share_worse_non_tie"] > 0.5) == (m["share_worse_non_tie"] > 0.5)).sum())
        out.append({"procedure": p, "n_cells": int(m["n_cells"]), "worse": int(m["worse"]), "better": int(m["better"]),
                    "ties": int(m["ties"]), "share_worse_all": m["share_worse_all"],
                    "share_worse_non_tie": m["share_worse_non_tie"], "stat_kind": r["stat_kind"],
                    "mean_test_stat": r["mean_test_stat"], "median_test_stat": r["median_test_stat"],
                    "spearman_mean_rho": r.get("spearman_mean_rho", np.nan),
                    "robust_runs_same_side_non_tie": f"{same}/{len(rr)}"})
    save(pd.DataFrame(out), "T5_selection")


def t6():
    t = rd(P_OLD / "T6_robustness.csv")
    ties, cw, eq, ms = (rd(T / f) for f in ["r2_selection_ties.csv", "r2_clark_west_nested.csv",
                                             "r2_equivalence.csv", "r2_model_sets.csv"])
    runs = list(t["run"])
    if (R / "robust" / "retune").exists() and "retune" not in runs:
        runs.append("retune")
    rows = []
    for run in runs:
        base = R / "tables" if run == "main" else R / "robust" / run / "tables"
        dm = rd(base / "dm_vs_rw.csv")
        g = dm[(dm["loss"] == "SE") & (dm["bandwidth"] == "h-1")]
        c = cw[(cw["run"] == run) & (cw["set"] == "all")]
        e = eq[(eq["run"] == run) & (eq["set"] == "all")].iloc[0]
        row = {"run": run,
               "better_than_RW_DM": int(((g["p_holm"] < 0.05) & (g["mean_diff_vs_RW"] < 0)).sum()),
               "better_than_RW_CW_nested": int((c["p_holm"] < 0.05).sum()), "CW_cells": len(c),
               "equivalent_1pct": int(e["equivalent_1pct"]), "cells": int(e["cells"]),
               "models": ms[ms["run"] == run]["models"].iloc[0]}
        old = t[t["run"] == run]
        for k in ["coverage90_h1_vol", "coverage90_h1_conf", "coverage90_h1_heur", "lowest_regret_model_h5"]:
            row[k] = old[k].iloc[0] if len(old) else np.nan
        if run == "retune":                                          # intervals and decisions of the retune run
            iv = rd(base / "intervals_pooled.csv")
            for meth in ["vol", "conf", "heur"]:
                x = iv[(iv["model"] == "RW") & (iv["method"] == meth) & (iv["h"] == 1) & (iv["level"] == 0.9)]
                row[f"coverage90_h1_{meth}"] = x["coverage"].iloc[0] if len(x) else np.nan
            dec = rd(base / "v2_decisions.csv")
            x = dec[(dec["block"] == "pooled") & (dec["storage_mult"] == 1) & (dec["side"] == "seller") &
                    (dec["basis_sd"] == 0) & (dec["h"] == 5)]
            row["lowest_regret_model_h5"] = x.sort_values("mean_regret")["model"].iloc[0] if len(x) else ""
        for p in ["P1", "P2", "P3", "P4"]:
            s = ties[(ties["run"] == run) & (ties["procedure"] == p)]
            row[f"{p}_share_worse_non_tie"] = s["share_worse_non_tie"].iloc[0] if len(s) else np.nan
        rows.append(row)
    save(pd.DataFrame(rows), "T6_robustness")


# ------------------------------------------------------------------ Online Resource 1
def supplementary():
    cw = rd(T / "r2_clark_west_nested.csv")
    save(cw[(cw["run"] == "main")].pivot_table(index=["set", "model"], columns="h", values="p_holm").reset_index(),
         "S_cw_nested")
    save(rd(T / "r2_gw.csv"), "S_gw")
    save(rd(T / "r2_equivalence.csv"), "S_equivalence")
    pooled = rd(T / "r2_iv_pooled.csv")
    lam = pooled[pooled["method"].str.startswith("vol") & (pooled["level"] == 0.9)]
    save(lam.assign(method=lam["method"].str.replace("vol_", "lambda "))
         .pivot_table(index=["set", "method"], columns="h", values=["coverage", "interval_score"]).reset_index(),
         "S_iv_lambda")
    blk = rd(T / "r2_iv_by_block.csv")
    b = blk[(blk["level"] == 0.9) & (blk["h"] == 1) & blk["method"].isin(METHODS)]
    save(b.assign(method=b["method"].map(LABEL)).pivot_table(index="method", columns="block", values="coverage").reset_index(),
         "S_iv_by_block_h1")
    dm = rd(T / "r2_iv_score_dm.csv")
    save(dm[dm["level"] == 0.9].assign(other=lambda d: d["other"].map(lambda x: LABEL.get(x, x)))
         [["set", "h", "other", "mean_score_base", "mean_score_other", "mean_diff", "DM", "p_holm"]], "S_iv_score_dm")
    # Holm over the five other constructions only (the three lambda variants excluded from the family)
    five = dm[(dm["level"] == 0.9) & dm["other"].isin(["conf", "heur", "garch_t", "fhs", "aci"])].copy()
    five["p_holm5"] = five.groupby(["set", "h"])["p"].transform(holm)
    save(five.assign(other=five["other"].map(LABEL))[["set", "h", "other", "mean_diff", "p", "p_holm5"]],
         "S_iv_score_dm_holm5")
    # grading rule of Sect. 5.4 for all six constructions: Kupiec p > 0.05 in >= 4 of 6 blocks and in B6 (90%, B1-B6)
    g = blk[(blk["set"] == "main") & (blk["level"] == 0.9) & blk["method"].isin(METHODS)].copy()
    g["ok"] = g["kupiec_p"] > 0.05
    grade = g.groupby(["method", "h"]).apply(
        lambda d: pd.Series({"blocks_not_rejected": int(d["ok"].sum()),
                             "B6_not_rejected": bool(d.loc[d["block"] == "B6", "ok"].all())})).reset_index()
    grade["consistent"] = (grade["blocks_not_rejected"] >= 4) & grade["B6_not_rejected"]
    save(grade.assign(method=grade["method"].map(LABEL)), "S_iv_grade")
    cc = rd(T / "r2_iv_christoffersen.csv")
    c = cc[(cc["level"] == 0.9) & cc["method"].isin(METHODS)]
    save(c.assign(method=c["method"].map(LABEL)).pivot_table(index=["set", "method"], columns="h",
                                                              values="p_cc_bonferroni").reset_index(), "S_iv_nonoverlap")
    base = R / "robust" / "retune" / "tables"
    if base.exists():
        new, old = rd(base / "v3_mae_ratio_ci.csv"), rd(T / "v3_mae_ratio_ci.csv")
        dmn = rd(base / "dm_vs_rw.csv")
        dmn = dmn[(dmn["loss"] == "SE") & (dmn["bandwidth"] == "h-1")]
        k = ["RF", "XGB", "GRU"]
        a = new[(new["set"] == "all") & new["model"].isin(k)][["model", "h", "ratio", "ci90_lo", "ci90_hi"]]
        o = old[(old["set"] == "all") & old["model"].isin(k)][["model", "h", "ratio"]].rename(columns={"ratio": "rMAE_tuned_once"})
        x = a.rename(columns={"ratio": "rMAE_retuned"}).merge(o, on=["model", "h"]) \
            .merge(dmn[["model", "h", "p_holm"]].rename(columns={"p_holm": "DM_p_holm"}), on=["model", "h"], how="left")
        save(x, "S_retune_accuracy")
    save(rd(T / "r2_p4_by_model.csv"), "S_p4_by_model")


def roll_tables():
    """Contract rolls (D-72). Returns, gaps and out-of-range distances in percent."""
    t = rd(T / "r2_roll_test.csv")
    pct = ["median_abs_roll", "median_abs_other", "mean_abs_roll", "mean_abs_other", "mean_signed_roll"]
    t[pct] = t[pct] * 100
    save(t, "S_roll_test", 4)
    d = rd(T / "r2_roll_days.csv")
    d = d[pd.to_datetime(d["date"]) >= pd.Timestamp("2020-12-01")].copy()
    d["date"] = pd.to_datetime(d["date"]).dt.date
    d[["r", "gap", "out"]] = d[["r", "gap", "out"]] * 100
    save(d.rename(columns={"r": "return_pct", "gap": "overnight_gap_pct", "out": "prev_close_outside_range_pct"}),
         "S_roll_days", 2)
    acc, dec = rd(T / "r2_roll_accuracy.csv"), rd(T / "r2_roll_decision.csv")
    a0 = acc[acc["version"] == "all"][["model", "h", "rMAE"]].rename(columns={"rMAE": "rMAE_all"})
    a1 = acc[acc["version"] == "excl_roll"][["model", "h", "n", "share_dropped", "rMAE", "dm_p_holm", "cw_p_holm"]]
    d1 = dec[dec["version"] == "excl_roll"][["model", "h", "regret_diff_vs_RW", "share_of_vpi", "p_holm"]]
    x = a0.merge(a1.rename(columns={"rMAE": "rMAE_excl", "dm_p_holm": "DM_p_holm", "cw_p_holm": "CW_p_holm"}),
                 on=["model", "h"]).merge(d1.rename(columns={"p_holm": "regret_p_holm"}), on=["model", "h"])
    save(x, "S_roll_accuracy")
    iv = rd(T / "r2_roll_intervals.csv")
    iv = iv[iv["method"].isin(METHODS) & (iv["level"] == 0.9)]
    save(iv.assign(method=iv["method"].map(LABEL)).drop(columns="level"), "S_roll_intervals")


def main():
    P.mkdir(parents=True, exist_ok=True)
    t2(), t3(), t5(), t6(), supplementary(), roll_tables()
    (P / "README.md").write_text(__doc__)
    print("written:", sorted(p.name for p in P.glob("*.csv")))


if __name__ == "__main__":
    main()
