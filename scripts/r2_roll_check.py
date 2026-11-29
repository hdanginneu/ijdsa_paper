"""Revision round 2: contract-roll days under the exchange rule, and their effect on RQ1-RQ3.

The continuous Investing.com series is not price-adjusted. If it moves to the next contract on a fixed day, the
close-to-close return on that day contains the calendar spread between the two contracts. The earlier check
(Sect. 3.1 of the first revision) placed the roll on the Monday of the week of the last trading day; this script
places it on the first trading day after the last trading day (LTD) of the front contract, as defined by ICE:
  delivery months up to May 2018: LTD = last business day of the delivery month
  delivery months from July 2018: LTD = fourth business day preceding the last business day of the month
Business days are approximated by the trading days in the price file (UK holidays are absent from the file).

Part 1  roll-day returns vs other days (full sample, before July 2018, from July 2018, before B1, B1-B6)
Part 2  B1-B6 roll days: return, overnight gap, distance of the previous close outside the day's range
Part 3  evaluation without origins whose target window (t, t+h] contains a roll day:
        accuracy (rMAE, DM and Clark-West with Holm), RW interval coverage, regret and share of VPI
Training data are unchanged (evaluation-only exclusion).

Outputs (results/tables):
  r2_roll_days.csv        every roll day with return, gap and out-of-range distance
  r2_roll_test.csv        Part 1
  r2_roll_accuracy.csv    Part 3, accuracy (all origins vs excluded)
  r2_roll_intervals.csv   Part 3, RW interval coverage (requires r2_iv_rows.csv.gz from r2_intervals.py)
  r2_roll_decision.csv    Part 3, regret difference vs RW and share of VPI
  r2_roll_check.md        summary
Usage:
    python scripts/r2_roll_check.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config as C, costs as K                           # noqa: E402
from src.data import build_table                                  # noqa: E402
from src.stats_tests import clark_west, dm_test, holm             # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze import ensemble, load                                # noqa: E402
from analyze_v3 import MAIN_SET, NOT_NESTED, paired, regret       # noqa: E402

OUT = C.RESULTS / "tables"
MONTHS = [1, 3, 5, 7, 9, 11]
RULE_CHANGE = pd.Timestamp("2018-07-01")       # first delivery month under the new LTD rule
B1_START = pd.Timestamp("2020-12-01")


# ------------------------------------------------------------------ roll days
def roll_days(dates):
    """First trading day after the LTD of each delivery month present in full in the data."""
    dates = pd.DatetimeIndex(dates)
    ym = dates.to_period("M")
    out = []
    for per in ym.unique():
        if per.month not in MONTHS:
            continue
        pos = np.where(ym == per)[0]
        if per.to_timestamp() < RULE_CHANGE:
            ltd = pos[-1]
        else:
            if len(pos) < 6:
                continue
            ltd = pos[-5]                          # 4th trading day before the last trading day of the month
        if ltd + 1 < len(dates):
            out.append(dates[ltd + 1])
    return pd.DatetimeIndex(out)


def price_frame():
    raw = pd.read_csv(C.COFFEE_FILE, parse_dates=["date"]).sort_values("date").set_index("date")
    raw = raw[raw.index >= C.START_DATE]
    pc = raw["close"].shift(1)
    f = pd.DataFrame({"close": raw["close"], "r": np.log(raw["close"] / pc),
                      "gap": np.log(raw["open"] / pc)}, index=raw.index)
    f["out"] = np.where(pc > raw["high"], np.log(pc / raw["high"]),
                        np.where(pc < raw["low"], np.log(pc / raw["low"]), 0.0))
    return f.iloc[1:]


def part1(f, rd):
    is_r = f.index.isin(rd)
    a = f["r"].abs()
    periods = {"full": f.index >= f.index[0], "before_2018-07": f.index < RULE_CHANGE,
               "from_2018-07": f.index >= RULE_CHANGE,
               "from_2018-07_before_B1": (f.index >= RULE_CHANGE) & (f.index < B1_START),
               "B1-B6": f.index >= B1_START}
    rows = []
    for name, m in periods.items():
        x, z = a[is_r & m], a[~is_r & m]
        q95, q99 = z.quantile(0.95), z.quantile(0.99)
        rows.append({"period": name, "n_roll": len(x), "n_other": len(z),
                     "median_abs_roll": x.median(), "median_abs_other": z.median(),
                     "mean_abs_roll": x.mean(), "mean_abs_other": z.mean(),
                     "mw_p_greater": stats.mannwhitneyu(x, z, alternative="greater").pvalue,
                     "share_roll_gt_p95_other": (x > q95).mean(), "share_roll_gt_p99_other": (x > q99).mean(),
                     "mean_signed_roll": f.loc[is_r & m, "r"].mean()})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ exclusion masks
def keep_mask(dates, rd, origin_dates, h):
    ex = np.isin(dates, rd).astype(int)
    cs = np.concatenate([[0], np.cumsum(ex)])
    pos = dates.get_indexer(pd.DatetimeIndex(origin_dates))
    end = np.minimum(pos + h, len(dates) - 1)
    return (cs[end + 1] - cs[pos + 1]) == 0                   # no roll day in (t, t+h]


def part3_accuracy(test, dates, rd):
    rows = []
    for h in C.HORIZONS:
        part = []
        for m in [x for x in MAIN_SET if x in set(test["label"])]:
            a, b = paired(test, m, h)
            od = a.index.get_level_values("origin_date")
            for version, keep in [("all", np.ones(len(a), bool)), ("excl_roll", keep_mask(dates, rd, od, h))]:
                ak, bk = a[keep], b[keep]
                ea, eb = ak["price_true"] - ak["price_pred"], bk["price_true"] - bk["price_pred"]
                _, _, p_dm = dm_test(ea ** 2, eb ** 2, h)
                p_cw = np.nan if m in NOT_NESTED else clark_west(ak["price_true"], bk["price_pred"],
                                                                  ak["price_pred"], h)[2]
                part.append({"version": version, "model": m, "h": h, "n": int(keep.sum()),
                             "share_dropped": 1 - keep.mean(), "rMAE": ea.abs().mean() / eb.abs().mean(),
                             "rMSE": (ea ** 2).mean() / (eb ** 2).mean(), "dm_p": p_dm, "cw_p": p_cw})
        for version in ["all", "excl_roll"]:
            sub = [r for r in part if r["version"] == version]
            for r, adj in zip(sub, holm([r["dm_p"] for r in sub])):
                r["dm_p_holm"] = adj
            nested = [r for r in sub if not np.isnan(r["cw_p"])]
            for r, adj in zip(nested, holm([r["cw_p"] for r in nested])):
                r["cw_p_holm"] = adj
        rows += part
    return pd.DataFrame(rows).drop(columns=["dm_p", "cw_p"])


def part3_intervals(dates, rd):
    f = OUT / "r2_iv_rows.csv.gz"
    if not f.exists():
        return None
    iv = pd.read_csv(f, parse_dates=["origin_date"])
    iv = iv[iv["set"] == "main"]
    rows = []
    for (meth, level, h), g in iv.groupby(["method", "level", "h"]):
        hit = ((g["price_true"] >= g["lo"]) & (g["price_true"] <= g["hi"])).to_numpy()
        keep = keep_mask(dates, rd, g["origin_date"], int(h))
        b4 = (g["block"] == "B4").to_numpy()
        rows.append({"method": meth, "level": level, "h": h, "n_all": len(g), "n_excl": int(keep.sum()),
                     "coverage_all": hit.mean(), "coverage_excl_roll": hit[keep].mean(),
                     "coverage_roll_windows": hit[~keep].mean() if (~keep).any() else np.nan,
                     "coverage_B4_all": hit[b4].mean(), "coverage_B4_excl_roll": hit[b4 & keep].mean()})
    return pd.DataFrame(rows)


def part3_decision(test, dec, dates, rd):
    rows = []
    for h in C.HORIZONS:
        part = []
        for m in [x for x in MAIN_SET if x in dec]:
            a, b = paired(test, m, h)
            od = a.index.get_level_values("origin_date")
            for version, keep in [("all", np.ones(len(a), bool)), ("excl_roll", keep_mask(dates, rd, od, h))]:
                idx = a.index[keep]
                rm, r0 = regret(dec, m, h, idx), regret(dec, "RW", h, idx)
                md, _, p = dm_test(rm, r0, h)
                part.append({"version": version, "model": m, "h": h, "n": int(keep.sum()),
                             "vpi": r0.mean(), "regret_diff_vs_RW": md,
                             "share_of_vpi": (r0.mean() - rm.mean()) / r0.mean(), "p": p})
        for version in ["all", "excl_roll"]:
            sub = [r for r in part if r["version"] == version]
            for r, adj in zip(sub, holm([r["p"] for r in sub])):
                r["p_holm"] = adj
        rows += part
    return pd.DataFrame(rows).drop(columns=["p"])


# ------------------------------------------------------------------ main
def md(df, digits=3):
    return df.round(digits).to_markdown(index=False)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    f = price_frame()
    rd = roll_days(f.index)
    days = f.loc[f.index.isin(rd), ["close", "r", "gap", "out"]].rename_axis("date").reset_index()
    days.to_csv(OUT / "r2_roll_days.csv", index=False)
    t1 = part1(f, rd)
    t1.to_csv(OUT / "r2_roll_test.csv", index=False)

    dates = build_table().index
    ens = ensemble(load())
    test = ens[ens["split"] == "test"].dropna(subset=["r_true"])
    ev = K.evaluate_rule(test, "seller")
    dec = {lab: g.set_index(["block", "origin_date", "h"]).sort_index() for lab, g in ev.groupby("label")}

    acc = part3_accuracy(test, dates, rd)
    acc.to_csv(OUT / "r2_roll_accuracy.csv", index=False)
    ivt = part3_intervals(dates, rd)
    if ivt is not None:
        ivt.to_csv(OUT / "r2_roll_intervals.csv", index=False)
    dect = part3_decision(test, dec, dates, rd)
    dect.to_csv(OUT / "r2_roll_decision.csv", index=False)

    ev_days = days[days["date"] >= B1_START]
    lines = ["# Roll-day check under the ICE last-trading-day rule", "",
             f"Roll days in file: {len(rd)}; in B1-B6: {len(ev_days)}.", "",
             "## Part 1: absolute returns on roll days vs other days", md(t1, 4), "",
             "## Part 2: roll days in B1-B6 (log returns)", md(ev_days, 4), "",
             "## Part 3a: accuracy, all origins vs without roll windows"]
    for version in ["all", "excl_roll"]:
        a = acc[acc["version"] == version]
        better = ((a["dm_p_holm"] < 0.05) & (a["rMAE"] < 1)).sum()
        cw = (a["cw_p_holm"] < 0.05).sum()
        lines.append(f"- {version}: mean share dropped {a['share_dropped'].mean():.3f}; "
                     f"DM Holm < 0.05 with rMAE < 1: {better}/{len(a)}; CW Holm < 0.05: {cw}/{a['cw_p_holm'].notna().sum()}")
    lines += ["", md(acc.pivot_table(index=["model"], columns=["version", "h"], values="rMAE").reset_index()), ""]
    if ivt is not None:
        keep = ivt[(ivt["level"] == 0.9) & (ivt["h"].isin([1, 5]))]
        lines += ["## Part 3b: RW interval coverage (90%, h = 1 and 5)", md(keep), ""]
    else:
        lines += ["## Part 3b skipped: run scripts/r2_intervals.py first", ""]
    lines += ["## Part 3c: decision (seller, sourced cost)",
              md(dect.pivot_table(index="model", columns=["version", "h"], values="share_of_vpi").reset_index()), "",
              f"- p_holm < 0.05: all {int((dect[dect.version == 'all'].p_holm < 0.05).sum())}, "
              f"excl_roll {int((dect[dect.version == 'excl_roll'].p_holm < 0.05).sum())}", ""]
    (OUT / "r2_roll_check.md").write_text("\n".join(lines))
    print("written:", [p.name for p in OUT.glob("r2_roll_*")])


if __name__ == "__main__":
    main()
