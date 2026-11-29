Revision round 2: tables for the revised manuscript and Online Resource 1.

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
