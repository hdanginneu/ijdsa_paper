| model       |   h |   rMAE |   ci90_lo |   ci90_hi |   DM_SE_p_holm | equivalence_1pct   |   CW_p_holm | CW_holm_set   |
|:------------|----:|-------:|----------:|----------:|---------------:|:-------------------|------------:|:--------------|
| ARIMA       |   1 |  1.002 |     1     |     1.004 |          1     | equivalent         |       1     | main          |
| ARIMA       |   3 |  1.001 |     1     |     1.002 |          1     | equivalent         |       0.664 | main          |
| ARIMA       |   5 |  1.001 |     1     |     1.002 |          1     | equivalent         |       1     | main          |
| ARIMA       |   7 |  1.001 |     1     |     1.001 |          1     | equivalent         |       0.984 | main          |
| RF          |   1 |  0.999 |     0.995 |     1.002 |          1     | equivalent         |       0.185 | main          |
| RF          |   3 |  1.003 |     0.994 |     1.014 |          1     | inconclusive       |       0.664 | main          |
| RF          |   5 |  1.005 |     0.993 |     1.018 |          1     | inconclusive       |       0.609 | main          |
| RF          |   7 |  1.007 |     0.993 |     1.022 |          1     | inconclusive       |       0.492 | main          |
| XGB         |   1 |  1     |     0.998 |     1.003 |          1     | equivalent         |       1     | main          |
| XGB         |   3 |  1.001 |     0.997 |     1.007 |          1     | equivalent         |       0.664 | main          |
| XGB         |   5 |  1.001 |     0.994 |     1.008 |          1     | equivalent         |       0.777 | main          |
| XGB         |   7 |  1.004 |     0.995 |     1.015 |          1     | inconclusive       |       0.751 | main          |
| GRU         |   1 |  1.005 |     1.001 |     1.009 |          0.74  | equivalent         |       1     | main          |
| GRU         |   3 |  1.018 |     1.006 |     1.03  |          0.255 | inconclusive       |       0.918 | main          |
| GRU         |   5 |  1.028 |     1.011 |     1.048 |          0.113 | worse              |       1     | main          |
| GRU         |   7 |  1.036 |     1.014 |     1.06  |          0.096 | worse              |       0.984 | main          |
| Chronos     |   1 |  1.077 |     1.053 |     1.103 |          0     | worse              |     nan     | not nested    |
| Chronos     |   3 |  1.034 |     1.014 |     1.055 |          0.638 | worse              |     nan     | not nested    |
| Chronos     |   5 |  1.03  |     1.009 |     1.055 |          1     | inconclusive       |     nan     | not nested    |
| Chronos     |   7 |  1.03  |     1.007 |     1.055 |          0.999 | inconclusive       |     nan     | not nested    |
| COMB        |   1 |  1.002 |     0.996 |     1.008 |          1     | equivalent         |     nan     | not nested    |
| COMB        |   3 |  1.003 |     0.997 |     1.008 |          1     | equivalent         |     nan     | not nested    |
| COMB        |   5 |  1.002 |     0.993 |     1.012 |          1     | inconclusive       |     nan     | not nested    |
| COMB        |   7 |  1.008 |     0.998 |     1.018 |          1     | inconclusive       |     nan     | not nested    |
| SHRINK-COMB |   1 |  1.001 |     0.996 |     1.005 |          1     | equivalent         |     nan     | not nested    |
| SHRINK-COMB |   3 |  1.003 |     0.998 |     1.009 |          1     | equivalent         |     nan     | not nested    |
| SHRINK-COMB |   5 |  1.005 |     0.996 |     1.015 |          1     | inconclusive       |     nan     | not nested    |
| SHRINK-COMB |   7 |  1.01  |     1.001 |     1.021 |          1     | inconclusive       |     nan     | not nested    |
| Drift       |   1 |  1     |     1     |     1.001 |          1     | equivalent         |       1     | all           |
| Drift       |   3 |  1.001 |     1     |     1.002 |          1     | equivalent         |       1     | all           |
| Drift       |   5 |  1.002 |     1     |     1.003 |          1     | equivalent         |       1     | all           |
| Drift       |   7 |  1.003 |     1.001 |     1.005 |          1     | equivalent         |       1     | all           |
