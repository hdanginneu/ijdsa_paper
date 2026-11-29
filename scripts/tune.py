"""Tune each learned model once, on block B1 only: fit on B1 pre-train, score on B1 validation.

The chosen hyperparameters are frozen for every block. With IJDSA_RETUNE_EACH_BLOCK=1 (robustness run
'retune', revision R2) the same procedure is applied to every block separately. Usage:
    python scripts/tune.py rf full
"""
import json
import sys
import time
from pathlib import Path

import optuna

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config as C                                       # noqa: E402
from src.data import build_table                                  # noqa: E402
from src.features import targets                                  # noqa: E402
from src.folds import make_blocks                                 # noqa: E402
from src.learned import fit_predict, price_mae, space             # noqa: E402

optuna.logging.set_verbosity(optuna.logging.WARNING)


def tuning_file(kind, variant, block=None):
    """Main run: one file per model (tuned on B1). Run 'retune': one file per model and block."""
    return C.TUNING / (f"{kind}_{variant}_{block}.json" if block else f"{kind}_{variant}.json")


def main(kind, variant):
    table = build_table()
    R = targets(table)
    blocks = make_blocks(table)
    if not C.RETUNE_EACH_BLOCK:
        blocks = [b for b in blocks if b.name == C.TUNE_ON_BLOCK]
    for b in blocks:
        f = tuning_file(kind, variant, b.name if C.RETUNE_EACH_BLOCK else None)
        if f.exists():
            print(kind, variant, b.name, "already tuned, skipped (hyperparameters are frozen)", flush=True)
            continue
        tune_block(table, R, kind, variant, b, f)


def tune_block(table, R, kind, variant, b, f):
    """Fit on the block's pre-train origins, score on its validation origins (both end before the block)."""
    def objective(trial):
        p = space(trial, kind)
        pred, ep = fit_predict(table, R, kind, p, variant, 42, b.pretrain, b.val, val_o=b.val)
        if ep is not None:
            trial.set_user_attr("best_epoch", ep)
        return price_mae(table, R, b.val, pred)

    t0 = time.time()
    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=42))
    study.optimize(objective, n_trials=C.N_TRIALS)
    out = {"kind": kind, "variant": variant, "block": b.name, "best_params": study.best_params,
           "best_val_mae": study.best_value, "seconds": round(time.time() - t0, 1),
           "trials": [{"params": t.params, "value": t.value, **t.user_attrs} for t in study.trials]}
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(out, indent=1, default=str))
    print(kind, variant, b.name, "best", round(study.best_value, 2), study.best_params, f"{out['seconds']}s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "full")
