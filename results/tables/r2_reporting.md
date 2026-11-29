# Revision round 2: corrections from saved tables

## Model selection with ties counted separately
| run            | procedure   |   n_cells |   worse |   better |   ties |   share_worse_all |   share_worse_non_tie |   w0_selected |   mean_ratio_non_tie |   median_ratio_non_tie |
|:---------------|:------------|----------:|--------:|---------:|-------:|------------------:|----------------------:|--------------:|---------------------:|-----------------------:|
| main           | P1          |        42 |      33 |        9 |      0 |             0.786 |                 0.786 |           nan |              nan     |                nan     |
| main           | P2          |        42 |      30 |        9 |      3 |             0.714 |                 0.769 |           nan |              nan     |                nan     |
| main           | P3          |        42 |      16 |       14 |     12 |             0.381 |                 0.533 |           nan |              nan     |                nan     |
| main           | P4          |       210 |      81 |       39 |     90 |             0.386 |                 0.675 |            90 |                1.009 |                  1.006 |
| arabica        | P1          |        42 |      29 |       13 |      0 |             0.69  |                 0.69  |           nan |              nan     |                nan     |
| arabica        | P2          |        42 |      28 |       13 |      1 |             0.667 |                 0.683 |           nan |              nan     |                nan     |
| arabica        | P3          |        42 |      19 |       13 |     10 |             0.452 |                 0.594 |           nan |              nan     |                nan     |
| arabica        | P4          |       210 |      79 |       41 |     90 |             0.376 |                 0.658 |            90 |                1.003 |                  1.003 |
| arabica_noflat | P1          |        42 |      20 |       22 |      0 |             0.476 |                 0.476 |           nan |              nan     |                nan     |
| arabica_noflat | P2          |        42 |      20 |       21 |      1 |             0.476 |                 0.488 |           nan |              nan     |                nan     |
| arabica_noflat | P3          |        42 |      15 |       15 |     12 |             0.357 |                 0.5   |           nan |              nan     |                nan     |
| arabica_noflat | P4          |       210 |      68 |       40 |    102 |             0.324 |                 0.63  |           102 |                1.003 |                  1.002 |
| lag1           | P1          |        42 |      28 |       14 |      0 |             0.667 |                 0.667 |           nan |              nan     |                nan     |
| lag1           | P2          |        42 |      23 |       11 |      8 |             0.548 |                 0.676 |           nan |              nan     |                nan     |
| lag1           | P3          |        42 |      15 |       15 |     12 |             0.357 |                 0.5   |           nan |              nan     |                nan     |
| lag1           | P4          |       126 |      45 |       20 |     61 |             0.357 |                 0.692 |            61 |                1.007 |                  1.003 |
| noflat         | P1          |        42 |      30 |       12 |      0 |             0.714 |                 0.714 |           nan |              nan     |                nan     |
| noflat         | P2          |        42 |      22 |       10 |     10 |             0.524 |                 0.688 |           nan |              nan     |                nan     |
| noflat         | P3          |        42 |      20 |       13 |      9 |             0.476 |                 0.606 |           nan |              nan     |                nan     |
| noflat         | P4          |       126 |      43 |       24 |     59 |             0.341 |                 0.642 |            59 |                1.001 |                  1.003 |
| retune         | P1          |        42 |      31 |       11 |      0 |             0.738 |                 0.738 |           nan |              nan     |                nan     |
| retune         | P2          |        42 |      30 |       11 |      1 |             0.714 |                 0.732 |           nan |              nan     |                nan     |
| retune         | P3          |        42 |      19 |       12 |     11 |             0.452 |                 0.613 |           nan |              nan     |                nan     |
| retune         | P4          |       168 |      82 |       30 |     56 |             0.488 |                 0.732 |            56 |                1.021 |                  1.008 |
| roll5y         | P1          |        42 |      30 |        4 |      8 |             0.714 |                 0.882 |           nan |              nan     |                nan     |
| roll5y         | P2          |        42 |      27 |        4 |     11 |             0.643 |                 0.871 |           nan |              nan     |                nan     |
| roll5y         | P3          |        42 |      19 |       14 |      9 |             0.452 |                 0.576 |           nan |              nan     |                nan     |
| roll5y         | P4          |       126 |      53 |       18 |     55 |             0.421 |                 0.746 |            55 |                1.009 |                  1.005 |
| usdlag7        | P1          |        42 |      30 |       12 |      0 |             0.714 |                 0.714 |           nan |              nan     |                nan     |
| usdlag7        | P2          |        42 |      25 |        9 |      8 |             0.595 |                 0.735 |           nan |              nan     |                nan     |
| usdlag7        | P3          |        42 |      16 |        8 |     18 |             0.381 |                 0.667 |           nan |              nan     |                nan     |
| usdlag7        | P4          |       126 |      53 |       17 |     56 |             0.421 |                 0.757 |            56 |                1.009 |                  1.005 |

## Clark-West, nested models only (Holm within horizon over this set)
Main set: ['ARIMA', 'GRU', 'RF', 'XGB']; cells with Holm p < 0.05: 0 of 28; smallest Holm p: 0.174

Cells with Holm p < 0.05 by run and set:
| run            | set   |   cells |   sig |
|:---------------|:------|--------:|------:|
| arabica        | all   |      56 |     0 |
| arabica        | main  |      28 |     0 |
| arabica_noflat | all   |      56 |     0 |
| arabica_noflat | main  |      28 |     0 |
| lag1           | all   |      42 |     0 |
| lag1           | main  |      21 |     0 |
| main           | all   |      91 |     0 |
| main           | main  |      28 |     0 |
| noflat         | all   |      42 |     0 |
| noflat         | main  |      21 |     0 |
| retune         | all   |      56 |     0 |
| retune         | main  |      28 |     0 |
| roll5y         | all   |      42 |     0 |
| roll5y         | main  |      21 |     0 |
| usdlag7        | all   |      42 |     0 |
| usdlag7        | main  |      21 |     0 |

## Giacomini-White (conditioning on trend and volatility state)
| loss   |   tests |   raw_p05 |   holm_p05 |
|:-------|--------:|----------:|-----------:|
| regret |      28 |        11 |          3 |
| se     |      28 |        13 |          5 |

|   h | model   | loss   |   GW_wald |   p_raw |   coef_const |   coef_trend |   coef_vol |   p_holm |
|----:|:--------|:-------|----------:|--------:|-------------:|-------------:|-----------:|---------:|
|   1 | Chronos | se     |    26.248 |   0     |      730.185 |      261.058 |    398.147 |    0     |
|   2 | RF      | regret |    13.438 |   0.004 |       -2.135 |       -7.469 |     -1.961 |    0.015 |
|   2 | Chronos | se     |    11.603 |   0.009 |      850.284 |      270.473 |     52.347 |    0.03  |
|   2 | GRU     | se     |    11.959 |   0.008 |      220.784 |     -324.2   |    159.288 |    0.03  |
|   3 | GRU     | regret |    11.722 |   0.008 |        5.302 |       -4.382 |     -1.586 |    0.034 |
|   3 | GRU     | se     |    12.16  |   0.007 |      499.501 |     -732.515 |    333.704 |    0.027 |
|   4 | GRU     | se     |    11.995 |   0.007 |      945.605 |    -1278.96  |    621.105 |    0.03  |
|   5 | GRU     | regret |    11.932 |   0.008 |        9.923 |       -6.732 |     -0.421 |    0.03  |

## Largest shares of VPI
| model       |   h |   share |   ci95_lo |   ci95_hi |
|:------------|----:|--------:|----------:|----------:|
| SHRINK-RF   |   7 |   0.08  |    -0.153 |     0.249 |
| SHRINK-RF   |   6 |   0.077 |    -0.146 |     0.24  |
| Chronos     |   1 |   0.076 |    -0.041 |     0.19  |
| Chronos     |   4 |   0.071 |    -0.136 |     0.243 |
| RF          |   6 |   0.067 |    -0.159 |     0.23  |
| SHRINK-RF   |   5 |   0.067 |    -0.141 |     0.223 |
| RF          |   7 |   0.066 |    -0.164 |     0.242 |
| SHRINK-COMB |   1 |   0.065 |    -0.051 |     0.172 |
| RF          |   2 |   0.063 |    -0.078 |     0.183 |
| RF          |   1 |   0.062 |    -0.041 |     0.154 |

## Models behind the cell counts of Table 6
| run            |   n_models |   n_cells | models                                                                                                                                          |
|:---------------|-----------:|----------:|:------------------------------------------------------------------------------------------------------------------------------------------------|
| main           |         17 |       119 | ARIMA; COMB; Chronos; DNN; Drift; GRU; GRU-price; LSTM; RF; SHRINK-COMB; SHRINK-Chronos; SHRINK-GRU; SHRINK-RF; SHRINK-XGB; SVR; XGB; XGB-price |
| arabica        |         12 |        84 | ARIMA; COMB; Chronos; Drift; GRU; RF; SHRINK-COMB; SHRINK-Chronos; SHRINK-GRU; SHRINK-RF; SHRINK-XGB; XGB                                       |
| arabica_noflat |         12 |        84 | ARIMA; COMB; Chronos; Drift; GRU; RF; SHRINK-COMB; SHRINK-Chronos; SHRINK-GRU; SHRINK-RF; SHRINK-XGB; XGB                                       |
| lag1           |          8 |        56 | ARIMA; COMB; Drift; GRU; SHRINK-COMB; SHRINK-GRU; SHRINK-XGB; XGB                                                                               |
| noflat         |          8 |        56 | ARIMA; COMB; Drift; RF; SHRINK-COMB; SHRINK-RF; SHRINK-XGB; XGB                                                                                 |
| retune         |         10 |        70 | ARIMA; COMB; Drift; GRU; RF; SHRINK-COMB; SHRINK-GRU; SHRINK-RF; SHRINK-XGB; XGB                                                                |
| roll5y         |          8 |        56 | ARIMA; COMB; Drift; RF; SHRINK-COMB; SHRINK-RF; SHRINK-XGB; XGB                                                                                 |
| usdlag7        |          8 |        56 | ARIMA; COMB; Drift; GRU; SHRINK-COMB; SHRINK-GRU; SHRINK-XGB; XGB                                                                               |

## Equivalence counts by margin (90% stationary-bootstrap interval)
| run            | set   |   cells |   equivalent_0.5pct |   worse_0.5pct |   better_0.5pct |   equivalent_1pct |   worse_1pct |   better_1pct |   equivalent_2pct |   worse_2pct |   better_2pct |
|:---------------|:------|--------:|--------------------:|---------------:|----------------:|------------------:|-------------:|--------------:|------------------:|-------------:|--------------:|
| main           | main  |      49 |                   8 |             12 |               0 |                18 |            8 |             0 |                34 |            1 |             0 |
| main           | all   |     119 |                  28 |             24 |               0 |                52 |           15 |             0 |                82 |            1 |             0 |
| arabica        | main  |      49 |                   9 |              6 |               0 |                21 |            4 |             0 |                40 |            3 |             0 |
| arabica        | all   |      84 |                  18 |              6 |               0 |                38 |            4 |             0 |                72 |            3 |             0 |
| arabica_noflat | main  |      49 |                   9 |              6 |               0 |                27 |            5 |             0 |                41 |            2 |             0 |
| arabica_noflat | all   |      84 |                  19 |              6 |               0 |                46 |            5 |             0 |                73 |            2 |             0 |
| lag1           | main  |      35 |                  11 |              5 |               0 |                20 |            2 |             0 |                30 |            0 |             0 |
| lag1           | all   |      56 |                  20 |              9 |               0 |                34 |            2 |             0 |                46 |            0 |             0 |
| noflat         | main  |      35 |                  13 |              0 |               0 |                26 |            0 |             0 |                34 |            0 |             0 |
| noflat         | all   |      56 |                  22 |              0 |               0 |                40 |            0 |             0 |                55 |            0 |             0 |
| retune         | main  |      42 |                   7 |             13 |               0 |                10 |            9 |             0 |                14 |            1 |             0 |
| retune         | all   |      70 |                  14 |             25 |               0 |                19 |           18 |             0 |                25 |            2 |             0 |
| roll5y         | main  |      35 |                   3 |              8 |               0 |                13 |            1 |             0 |                22 |            0 |             0 |
| roll5y         | all   |      56 |                   4 |              8 |               0 |                19 |            1 |             0 |                39 |            0 |             0 |
| usdlag7        | main  |      35 |                  10 |              6 |               0 |                18 |            3 |             0 |                27 |            0 |             0 |
| usdlag7        | all   |      56 |                  18 |             12 |               0 |                31 |            5 |             0 |                42 |            0 |             0 |
