"""Revision round 2: further evaluation of the RW prediction intervals (RQ2).

Everything here is for the random walk, whose return forecast is zero, so only the price series and the block
boundaries are needed (no learned model is re-estimated). Blocks, calibration sets and the gap are those of the
main run (src.folds). Each construction uses only data observed at the forecast origin.

Constructions (levels 80/90/95%, h = 1..7):
  conf        static conformal: finite-sample quantiles of calibration errors (as in the paper)
  vol_<lam>   volatility-scaled conformal with EWMA decay lam in {0.90, 0.94, 0.97, 0.99} (0.94 = paper)
  heur        P_hat +/- z * RMSE_cal(h = 1) * sqrt(h)  (rule of the earlier version, as in the paper)
  garch_t     GARCH(1,1) with Student-t errors, zero mean, estimated once per block on all daily returns up to
              the first origin of the block; h-step quantiles of the cumulative return by simulation
  fhs         filtered historical simulation: the same GARCH filter, innovations resampled from the
              standardised residuals of the estimation sample
  aci         adaptive conformal inference (Gibbs and Candes 2021) on the static conformal scores |e|,
              gamma = 0.005, alpha reset to its nominal value at the start of each block; a miss enters the
              update only once its target is observed (delay h)

Evaluation sets:
  main  B1..B6 of the paper
  pre   four blocks of 250 origins placed immediately before B1, built with the same rules. These origins were
        used for training and calibration, but no prediction interval was evaluated on them before this script,
        and all settings above were fixed before running it.

Outputs (results/tables):
  r2_iv_pooled.csv        coverage, mean width, interval score, Kupiec p   (set x method x level x h)
  r2_iv_by_block.csv      the same by block
  r2_iv_christoffersen.csv conditional coverage at h = 1 and, for h > 1, on the h non-overlapping
                          subsequences of origins (Diebold, Gunther and Tay 1998); Bonferroni over subsequences
  r2_iv_score_dm.csv      DM tests on the interval score: vol_0.94 against each other construction, Holm within
                          set x level x h
  r2_iv_check.md          replication check against the frozen intervals_pooled.csv
  r2_iv_rows.csv.gz       every interval (for re-use)
Usage:
    python scripts/r2_intervals.py
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config as C                                       # noqa: E402
from src.data import build_table                                  # noqa: E402
from src.features import targets                                  # noqa: E402
from src.folds import _block, make_blocks                         # noqa: E402
from src.intervals import _q, interval_score                      # noqa: E402
from src.stats_tests import christoffersen, dm_test, holm, kupiec  # noqa: E402

OUT = C.RESULTS / "tables"
LEVELS = C.INTERVAL_LEVELS
LAMBDAS = [0.90, 0.94, 0.97, 0.99]
N_PRE_BLOCKS = 4
ACI_GAMMA = 0.005
N_SIM = 2000 if not C.SMOKE else 200
SIM_SEED = 2026
BASE = "vol_0.94"


# ------------------------------------------------------------------ blocks
def all_blocks(table):
    main = make_blocks(table)
    o1 = int(main[0].origins[0])
    n_pre = C.EARLY_BLOCK_N
    pre = []
    for k in range(N_PRE_BLOCKS, 0, -1):
        first = o1 - k * n_pre
        pre.append(_block(f"P{N_PRE_BLOCKS - k + 1}", first, first + n_pre - 1, len(table)))
    return [("main", b) for b in main] + [("pre", b) for b in pre]


# ------------------------------------------------------------------ volatility filters
def ewma_var(ret, lam):
    """Value at position i uses returns up to i (RiskMetrics recursion, same as analyze.ewma_sigma)."""
    return pd.Series(ret).pow(2).ewm(alpha=1 - lam, adjust=False).mean().to_numpy()


def garch_fit(ret_est):
    """GARCH(1,1)-t, zero mean, on returns in percent. Returns params and standardised residuals."""
    from arch import arch_model
    res = arch_model(100 * ret_est, mean="Zero", vol="GARCH", p=1, q=1, dist="t").fit(disp="off")
    p = res.params
    z = (100 * ret_est / res.conditional_volatility)
    return {"omega": p["omega"], "alpha": p["alpha[1]"], "beta": p["beta[1]"], "nu": p["nu"]}, np.asarray(z)


def garch_next_var(ret_pct, par, upto):
    """sigma^2_{i+1} for every i <= upto, from returns 1..upto (percent), fixed parameters."""
    om, a, b = par["omega"], par["alpha"], par["beta"]
    s2 = np.empty(upto + 1)
    s2[0] = np.var(ret_pct[1:upto + 1])                   # start value; the recursion forgets it quickly
    for i in range(1, upto + 1):
        s2[i] = om + a * ret_pct[i] ** 2 + b * s2[i - 1]  # variance of r_{i+1} given data up to i
    return s2


def simulate_quantiles(s2_next, par, innov, rng, probs):
    """Quantiles of the cumulative h-step return (log, not percent) for each origin.

    s2_next: (n_orig,) variance of the next daily return (percent^2). innov(size) draws standardised shocks.
    Returns array (n_orig, len(HORIZONS), len(probs)).
    """
    om, a, b = par["omega"], par["alpha"], par["beta"]
    n = len(s2_next)
    cum = np.zeros((n, N_SIM))
    s2 = np.repeat(s2_next[:, None], N_SIM, axis=1)
    out = np.empty((n, len(C.HORIZONS), len(probs)))
    for j in range(max(C.HORIZONS)):
        r = np.sqrt(s2) * innov((n, N_SIM))
        cum += r
        if j + 1 in C.HORIZONS:
            out[:, C.HORIZONS.index(j + 1), :] = np.quantile(cum, probs, axis=1).T / 100.0
        s2 = om + a * r ** 2 + b * s2
    return out


# ------------------------------------------------------------------ interval construction
def build_block(set_name, b, table, R, ret, ewma, rng):
    price = table["price"].to_numpy()
    rows = []
    cal_o, test_o = b.val, b.origins
    # GARCH parameters: estimated once, on all returns observed at the first origin of the block
    first = int(test_o[0])
    ret_pct = 100 * ret
    par, z_std = garch_fit(ret[1:first + 1])
    s2 = garch_next_var(ret_pct, par, int(test_o[-1]))
    probs = sorted({p for L in LEVELS for p in ((1 - L) / 2, (1 + L) / 2)})
    nu = par["nu"]
    t_scale = np.sqrt((nu - 2) / nu)
    q_t = simulate_quantiles(s2[test_o], par, lambda size: rng.standard_t(nu, size=size) * t_scale, rng, probs)
    q_f = simulate_quantiles(s2[test_o], par, lambda size: rng.choice(z_std, size=size, replace=True), rng, probs)
    pidx = {p: k for k, p in enumerate(probs)}

    for j, h in enumerate(C.HORIZONS):
        ok_c = cal_o[np.isfinite(R[cal_o, j])]
        ok_t = test_o[np.isfinite(R[test_o, j])]
        tpos = np.searchsorted(test_o, ok_t)
        e = R[ok_c, j]                                     # RW forecast = 0, so the error is the realised return
        y = price[ok_t] * np.exp(R[ok_t, j])
        p0 = price[ok_t]
        rmse1 = np.sqrt(np.mean((price[cal_o[np.isfinite(R[cal_o, 0])]] *
                                 (np.exp(R[cal_o[np.isfinite(R[cal_o, 0])], 0]) - 1)) ** 2))
        for L in LEVELS:
            lo_p, hi_p = (1 - L) / 2, (1 + L) / 2
            bounds = {"conf": (_q(e, lo_p), _q(e, hi_p))}
            for lam in LAMBDAS:
                sc_c, sc_t = np.sqrt(ewma[lam][ok_c] * h), np.sqrt(ewma[lam][ok_t] * h)
                bounds[f"vol_{lam:.2f}"] = (_q(e / sc_c, lo_p) * sc_t, _q(e / sc_c, hi_p) * sc_t)
            bounds["garch_t"] = (q_t[tpos, j, pidx[lo_p]], q_t[tpos, j, pidx[hi_p]])
            bounds["fhs"] = (q_f[tpos, j, pidx[lo_p]], q_f[tpos, j, pidx[hi_p]])
            bounds["aci"] = aci_bounds(np.abs(e), R[ok_t, j], h, L)
            zc = stats.norm.ppf((1 + L) / 2)
            for meth, (lo, hi) in bounds.items():
                plo, phi = p0 * np.exp(lo), p0 * np.exp(hi)
                rows.append(pd.DataFrame({"set": set_name, "block": b.name, "origin": ok_t,
                                          "origin_date": table.index[ok_t], "h": h, "level": L, "method": meth,
                                          "price_true": y, "lo": plo, "hi": phi}))
            rows.append(pd.DataFrame({"set": set_name, "block": b.name, "origin": ok_t,
                                      "origin_date": table.index[ok_t], "h": h, "level": L, "method": "heur",
                                      "price_true": y, "lo": p0 - zc * rmse1 * np.sqrt(h),
                                      "hi": p0 + zc * rmse1 * np.sqrt(h)}))
    return rows


def aci_bounds(scores, r_true, h, L):
    """Symmetric ACI interval on |e| scores; misses are fed back with a delay of h origins."""
    alpha0 = 1 - L
    n = len(r_true)
    a = np.full(n, alpha0)
    err = np.zeros(n)
    half = np.empty(n)
    floor = 1.0 / (len(scores) + 1)                        # alpha below this would mean an infinite interval
    for i in range(n):
        if i >= 1:
            a[i] = a[i - 1] + (ACI_GAMMA * (alpha0 - err[i - h]) if i - h >= 0 else 0.0)
        half[i] = _q(scores, 1 - max(a[i], floor))
        err[i] = float(abs(r_true[i]) > half[i])
    return -half, half


# ------------------------------------------------------------------ evaluation
def evaluate(iv, by):
    out = []
    for key, g in iv.groupby(by):
        hit = ((g["price_true"] >= g["lo"]) & (g["price_true"] <= g["hi"])).astype(float)
        L = g["level"].iloc[0]
        _, p = kupiec(hit, L)
        out.append({**dict(zip(by, key)), "n": len(g), "coverage": hit.mean(), "mean_width": (g["hi"] - g["lo"]).mean(),
                    "interval_score": interval_score(g["price_true"], g["lo"], g["hi"], L).mean(), "kupiec_p": p})
    return pd.DataFrame(out)


def conditional_coverage(iv):
    out = []
    for (s, m, L, h), g in iv.groupby(["set", "method", "level", "h"]):
        g = g.sort_values(["block", "origin"])
        pcs = []
        for k in range(h):                                  # h = 1: one sequence; h > 1: h non-overlapping ones
            segs = []
            for _, gb in g.groupby("block"):
                gb = gb.sort_values("origin")
                pos = np.arange(len(gb))
                sub = gb[pos % h == k]
                segs.append(((sub["price_true"] >= sub["lo"]) & (sub["price_true"] <= sub["hi"])).astype(float).to_numpy())
            cc = christoffersen(segs, L)
            pcs.append(cc)
        p_cc = np.array([c["p_cc"] for c in pcs])
        p_uc = np.array([c["p_uc"] for c in pcs])
        p_ind = np.array([c["p_ind"] for c in pcs])
        out.append({"set": s, "method": m, "level": L, "h": h, "n_subsequences": h,
                    "min_p_uc": p_uc.min(), "min_p_ind": p_ind.min(), "min_p_cc": p_cc.min(),
                    "p_cc_bonferroni": min(1.0, h * p_cc.min()),
                    "n_sub_rejected_cc_5pct": int((p_cc < 0.05).sum())})
    return pd.DataFrame(out)


def score_dm(iv):
    iv = iv.assign(score=interval_score(iv["price_true"], iv["lo"], iv["hi"], iv["level"]))
    out = []
    for (s, L, h), g in iv.groupby(["set", "level", "h"]):
        w = g.pivot_table(index=["block", "origin"], columns="method", values="score").sort_index()
        part = []
        for m in [c for c in w.columns if c != BASE]:
            d = w[[BASE, m]].dropna()
            md, stat, p = dm_test(d[BASE], d[m], h)
            part.append({"set": s, "level": L, "h": h, "base": BASE, "other": m, "n": len(d),
                         "mean_score_base": d[BASE].mean(), "mean_score_other": d[m].mean(),
                         "mean_diff": md, "DM": stat, "p": p})
        for r, a in zip(part, holm([r["p"] for r in part])):
            r["p_holm"] = a
        out += part
    return pd.DataFrame(out)


def check(pooled):
    f = OUT / "intervals_pooled.csv"
    if not f.exists():
        return "frozen intervals_pooled.csv not found"
    old = pd.read_csv(f)
    old = old[old["model"] == "RW"]
    m = {"conf": "conf", "vol": "vol_0.94", "heur": "heur"}
    lines = ["| method | level | h | coverage (frozen) | coverage (here) | IS (frozen) | IS (here) |", "|---|---|---|---|---|---|---|"]
    worst = 0.0
    for _, r in old.iterrows():
        n = pooled[(pooled["set"] == "main") & (pooled["method"] == m[r["method"]]) &
                   (pooled["level"] == r["level"]) & (pooled["h"] == r["h"])]
        if not len(n):
            continue
        n = n.iloc[0]
        worst = max(worst, abs(n["coverage"] - r["coverage"]), abs(n["interval_score"] / r["interval_score"] - 1))
        if r["level"] == 0.9:
            lines.append(f"| {r['method']} | {r['level']} | {r['h']} | {r['coverage']:.4f} | {n['coverage']:.4f} | "
                         f"{r['interval_score']:.2f} | {n['interval_score']:.2f} |")
    return f"Largest absolute difference (coverage, or relative difference of the interval score): {worst:.2e}\n\n" + "\n".join(lines)


def main():
    t0 = time.time()
    table = build_table()
    R = targets(table)
    ret = table["ret"].to_numpy()
    ewma = {lam: ewma_var(ret, lam) for lam in LAMBDAS}
    rng = np.random.default_rng(SIM_SEED)
    rows = []
    for set_name, b in all_blocks(table):
        rows += build_block(set_name, b, table, R, ret, ewma, rng)
        print(set_name, b.name, table.index[b.origins[0]].date(), table.index[b.origins[-1]].date(),
              f"{time.time() - t0:.0f}s", flush=True)
    iv = pd.concat(rows, ignore_index=True)
    OUT.mkdir(parents=True, exist_ok=True)
    iv.to_csv(OUT / "r2_iv_rows.csv.gz", index=False)
    pooled = evaluate(iv, ["set", "method", "level", "h"])
    pooled.to_csv(OUT / "r2_iv_pooled.csv", index=False)
    evaluate(iv, ["set", "block", "method", "level", "h"]).to_csv(OUT / "r2_iv_by_block.csv", index=False)
    conditional_coverage(iv).to_csv(OUT / "r2_iv_christoffersen.csv", index=False)
    score_dm(iv).to_csv(OUT / "r2_iv_score_dm.csv", index=False)
    (OUT / "r2_iv_check.md").write_text("# Replication check of the paper's RW intervals\n\n" + check(pooled) + "\n")
    print(check(pooled).splitlines()[0])
    print("done", f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
