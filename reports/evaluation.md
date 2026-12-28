# FleetSense Phase 2: Evaluation Report

Honest rolling-origin backtest across 4 Mon–Sun folds (`fold_1`–`fold_4`, `178,080` zone-hour rows, `265` taxi zones) comparing LightGBM (`lgbm_l1`, `lgbm_poisson`) and `statsmodels_stl_arima` against `seasonal_naive_168h` (PRD `FR-2.04`, `NFR-04`, `AC-2.1`, `AC-2.5`).

Champion model selected (`docs/decisions/0003-model-selection.md`): **`lgbm_l1`** (MLflow run ID `cf4273279cd14b5090ad681e7ca55516`).

## Evaluation

### 1. Overall (all zones, all 4 folds)

| model_name | segment | mae | sn_mae | mae_diff_vs_sn | mae_skill_pct_vs_sn | rmse | wape | bias | loses_to_sn |
|---|---|---|---|---|---|---|---|---|---|
| seasonal_naive_168h | all_zones | 6.4338 | 6.4338 | 0.0000 | +0.00% | 22.3080 | 0.3073 | -2.7780 | No |
| lgbm_l1 | all_zones | 5.3635 | 6.4338 | -1.0703 | +16.64% | 18.0032 | 0.2561 | -3.3800 | No |
| statsmodels_stl_arima | all_zones | 5.3677 | 6.4338 | -1.0662 | +16.57% | 16.7742 | 0.2563 | -1.5180 | No |
| lgbm_poisson | all_zones | 5.4151 | 6.4338 | -1.0187 | +15.83% | 18.0677 | 0.2586 | -2.7626 | No |

### 2. By zone group (`zone_tier`, fold-scoped)

| model_name | segment | mae | sn_mae | mae_diff_vs_sn | mae_skill_pct_vs_sn | rmse | wape | bias | loses_to_sn |
|---|---|---|---|---|---|---|---|---|---|
| statsmodels_stl_arima | high | 27.6750 | 34.5074 | -6.8324 | +19.80% | 44.5752 | 0.2124 | -10.4275 | No |
| lgbm_poisson | high | 29.2126 | 34.5074 | -5.2948 | +15.34% | 48.4716 | 0.2242 | -18.3521 | No |
| lgbm_l1 | high | 29.2666 | 34.5074 | -5.2408 | +15.19% | 48.2838 | 0.2247 | -20.5674 | No |
| seasonal_naive_168h | high | 34.5074 | 34.5074 | 0.0000 | +0.00% | 60.0083 | 0.2649 | -18.4234 | No |
| lgbm_l1 | low | 1.0057 | 1.3341 | -0.3283 | +24.61% | 2.9456 | 0.6153 | -0.3418 | No |
| lgbm_poisson | low | 1.0744 | 1.3341 | -0.2596 | +19.46% | 2.8158 | 0.6573 | -0.0079 | No |
| statsmodels_stl_arima | low | 1.2867 | 1.3341 | -0.0473 | +3.55% | 3.3956 | 0.7872 | -0.0002 | No |
| seasonal_naive_168h | low | 1.3341 | 1.3341 | 0.0000 | +0.00% | 3.1317 | 0.8162 | 0.0302 | No |
| lgbm_l1 | medium | 6.5380 | 7.8433 | -1.3053 | +16.64% | 11.7345 | 0.3097 | -3.4752 | No |
| lgbm_poisson | medium | 6.6299 | 7.8433 | -1.2133 | +15.47% | 11.8505 | 0.3141 | -2.6151 | No |
| statsmodels_stl_arima | medium | 6.7965 | 7.8433 | -1.0468 | +13.35% | 11.5954 | 0.3220 | -1.1804 | No |
| seasonal_naive_168h | medium | 7.8433 | 7.8433 | 0.0000 | +0.00% | 14.3856 | 0.3715 | -2.7885 | No |
| lgbm_l1 | sparse | 0.0266 | 0.0532 | -0.0265 | +49.89% | 0.1719 | 1.0014 | -0.0265 | No |
| seasonal_naive_168h | sparse | 0.0532 | 0.0532 | 0.0000 | +0.00% | 0.2500 | 1.9985 | 0.0059 | No |
| statsmodels_stl_arima | sparse | 0.0535 | 0.0532 | 0.0004 | -0.71% | 0.1818 | 2.0126 | 0.0046 | YES (worse) |
| lgbm_poisson | sparse | 0.0572 | 0.0532 | 0.0041 | -7.69% | 0.1670 | 2.1521 | 0.0082 | YES (worse) |

### 3. By hour band

| model_name | segment | mae | sn_mae | mae_diff_vs_sn | mae_skill_pct_vs_sn | rmse | wape | bias | loses_to_sn |
|---|---|---|---|---|---|---|---|---|---|
| lgbm_l1 | am_peak | 4.3451 | 5.4201 | -1.0749 | +19.83% | 12.0071 | 0.2713 | -2.6782 | No |
| lgbm_poisson | am_peak | 4.4126 | 5.4201 | -1.0075 | +18.59% | 12.1376 | 0.2755 | -2.3668 | No |
| statsmodels_stl_arima | am_peak | 4.6511 | 5.4201 | -0.7690 | +14.19% | 11.9819 | 0.2904 | -1.3239 | No |
| seasonal_naive_168h | am_peak | 5.4201 | 5.4201 | 0.0000 | +0.00% | 15.7357 | 0.3385 | -2.6028 | No |
| statsmodels_stl_arima | evening | 7.3761 | 9.4164 | -2.0404 | +21.67% | 23.3068 | 0.2759 | -2.5419 | No |
| lgbm_l1 | evening | 7.5190 | 9.4164 | -1.8974 | +20.15% | 24.7941 | 0.2813 | -4.5954 | No |
| lgbm_poisson | evening | 7.6121 | 9.4164 | -1.8043 | +19.16% | 24.6704 | 0.2848 | -3.9603 | No |
| seasonal_naive_168h | evening | 9.4164 | 9.4164 | 0.0000 | +0.00% | 31.4226 | 0.3523 | -4.2568 | No |
| statsmodels_stl_arima | midday | 5.4137 | 6.2132 | -0.7995 | +12.87% | 15.1883 | 0.2068 | -1.6760 | No |
| lgbm_poisson | midday | 5.5044 | 6.2132 | -0.7088 | +11.41% | 16.1698 | 0.2102 | -3.1315 | No |
| lgbm_l1 | midday | 5.6141 | 6.2132 | -0.5991 | +9.64% | 16.4316 | 0.2144 | -3.8271 | No |
| seasonal_naive_168h | midday | 6.2132 | 6.2132 | 0.0000 | +0.00% | 18.3223 | 0.2373 | -2.6338 | No |
| lgbm_l1 | night | 3.0332 | 3.9417 | -0.9085 | +23.05% | 13.7594 | 0.4028 | -1.6419 | No |
| statsmodels_stl_arima | night | 3.3907 | 3.9417 | -0.5511 | +13.98% | 12.5663 | 0.4502 | -0.4908 | No |
| lgbm_poisson | night | 3.3976 | 3.9417 | -0.5441 | +13.80% | 15.0712 | 0.4511 | -1.1333 | No |
| seasonal_naive_168h | night | 3.9417 | 3.9417 | 0.0000 | +0.00% | 18.8245 | 0.5234 | -1.3196 | No |
| statsmodels_stl_arima | pm_peak | 6.9723 | 8.5341 | -1.5618 | +18.30% | 20.4591 | 0.2157 | -1.9917 | No |
| lgbm_poisson | pm_peak | 7.1131 | 8.5341 | -1.4210 | +16.65% | 21.6747 | 0.2200 | -3.8514 | No |
| lgbm_l1 | pm_peak | 7.3461 | 8.5341 | -1.1880 | +13.92% | 22.2893 | 0.2273 | -4.8032 | No |
| seasonal_naive_168h | pm_peak | 8.5341 | 8.5341 | 0.0000 | +0.00% | 26.7541 | 0.2640 | -3.8785 | No |

### 4. By rolling-origin fold

| model_name | segment | mae | sn_mae | mae_diff_vs_sn | mae_skill_pct_vs_sn | rmse | wape | bias | loses_to_sn |
|---|---|---|---|---|---|---|---|---|---|
| statsmodels_stl_arima | fold_1 | 5.7674 | 6.1718 | -0.4044 | +6.55% | 17.9880 | 0.3003 | -1.5027 | No |
| seasonal_naive_168h | fold_1 | 6.1718 | 6.1718 | 0.0000 | +0.00% | 19.8595 | 0.3214 | -3.0574 | No |
| lgbm_l1 | fold_1 | 6.2895 | 6.1718 | 0.1178 | -1.91% | 20.6243 | 0.3275 | -5.1624 | YES (worse) |
| lgbm_poisson | fold_1 | 6.3502 | 6.1718 | 0.1784 | -2.89% | 21.2514 | 0.3307 | -4.8715 | YES (worse) |
| lgbm_l1 | fold_2 | 3.7355 | 4.4725 | -0.7370 | +16.48% | 11.6743 | 0.1775 | -1.7496 | No |
| lgbm_poisson | fold_2 | 3.8169 | 4.4725 | -0.6556 | +14.66% | 11.7396 | 0.1814 | -1.3950 | No |
| seasonal_naive_168h | fold_2 | 4.4725 | 4.4725 | 0.0000 | +0.00% | 13.6171 | 0.2125 | -1.2139 | No |
| statsmodels_stl_arima | fold_2 | 4.7175 | 4.4725 | 0.2451 | -5.48% | 13.7211 | 0.2242 | -1.8862 | YES (worse) |
| lgbm_l1 | fold_3 | 3.5199 | 5.0193 | -1.4994 | +29.87% | 10.5616 | 0.1761 | 0.5080 | No |
| lgbm_poisson | fold_3 | 3.9637 | 5.0193 | -1.0557 | +21.03% | 10.9946 | 0.1983 | 1.5851 | No |
| statsmodels_stl_arima | fold_3 | 4.3416 | 5.0193 | -0.6778 | +13.50% | 12.6134 | 0.2172 | 0.8665 | No |
| seasonal_naive_168h | fold_3 | 5.0193 | 5.0193 | 0.0000 | +0.00% | 16.1906 | 0.2511 | 0.9616 | No |
| statsmodels_stl_arima | fold_4 | 6.6441 | 10.0717 | -3.4276 | +34.03% | 21.3204 | 0.2824 | -3.5495 | No |
| lgbm_poisson | fold_4 | 7.5298 | 10.0717 | -2.5419 | +25.24% | 24.4018 | 0.3201 | -6.3690 | No |
| lgbm_l1 | fold_4 | 7.9092 | 10.0717 | -2.1626 | +21.47% | 24.9653 | 0.3362 | -7.1162 | No |
| seasonal_naive_168h | fold_4 | 10.0717 | 10.0717 | 0.0000 | +0.00% | 33.8913 | 0.4281 | -7.8024 | No |

### 5. By courier district (rolled-up client view, FR-2.08 / AC-2.5)

> **Aggregation note:** At the zone level, `lgbm_l1` wins MAE (`5.3635` vs `statsmodels_stl_arima`'s `5.3677`). When zone forecasts are **summed to courier districts**, L1's median-seeking downward bias compounds across zones (`bias = -81.43` trips/district-hour), so `statsmodels_stl_arima` (`MAE = 83.99`, `+26.63%` vs SN) and `lgbm_poisson` (`MAE = 101.84`, `+11.03%`) outperform `lgbm_l1` (`MAE = 102.55`, `+10.41%`) on summed district totals. A `v2.1` district-planning model should evaluate a mean-objective or reconciled hierarchical model.

| model_name | segment | mae | sn_mae | mae_diff_vs_sn | mae_skill_pct_vs_sn | rmse | wape | bias | loses_to_sn |
|---|---|---|---|---|---|---|---|---|---|
| seasonal_naive_168h | all_districts | 114.4693 | 114.4693 | 0.0000 | +0.00% | 288.1495 | 0.2269 | -66.9255 | No |
| lgbm_l1 | all_districts | 102.5506 | 114.4693 | -11.9187 | +10.41% | 237.1169 | 0.2033 | -81.4284 | No |
| statsmodels_stl_arima | all_districts | 83.9856 | 114.4693 | -30.4837 | +26.63% | 178.5756 | 0.1665 | -36.5690 | No |
| lgbm_poisson | all_districts | 101.8413 | 114.4693 | -12.6280 | +11.03% | 236.6699 | 0.2019 | -66.5535 | No |

#### `lgbm_l1` error by district

| model_name | segment | mae | sn_mae | mae_diff_vs_sn | mae_skill_pct_vs_sn | rmse | wape | bias | loses_to_sn |
|---|---|---|---|---|---|---|---|---|---|
| lgbm_l1 | manhattan_midtown | 404.3320 | 430.3318 | -25.9999 | +6.04% | 597.7544 | 0.1823 | -351.3460 | No |
| lgbm_l1 | manhattan_lower | 214.1633 | 252.6964 | -38.5332 | +15.25% | 367.6330 | 0.2280 | -175.8360 | No |
| lgbm_l1 | manhattan_ues | 171.6537 | 200.4494 | -28.7957 | +14.37% | 264.2091 | 0.1961 | -141.8261 | No |
| lgbm_l1 | manhattan_uws | 112.2949 | 116.1890 | -3.8941 | +3.35% | 168.0411 | 0.1947 | -81.5974 | No |
| lgbm_l1 | airports | 86.1400 | 101.6964 | -15.5564 | +15.30% | 126.3191 | 0.2164 | -49.5483 | No |
| lgbm_l1 | brooklyn | 44.1342 | 55.0432 | -10.9089 | +19.82% | 65.8338 | 0.2323 | -28.2119 | No |
| lgbm_l1 | manhattan_upper | 42.7663 | 44.7366 | -1.9703 | +4.40% | 60.9993 | 0.2602 | -26.9561 | No |
| lgbm_l1 | queens | 37.0210 | 39.1920 | -2.1710 | +5.54% | 60.0108 | 0.2742 | -29.8388 | No |
| lgbm_l1 | bronx | 11.6798 | 13.8304 | -2.1505 | +15.55% | 18.0264 | 0.2826 | -8.7823 | No |
| lgbm_l1 | special_unassigned | 3.4470 | 4.3765 | -0.9295 | +21.24% | 4.6156 | 0.3129 | -1.3468 | No |
| lgbm_l1 | staten_island | 0.4243 | 0.6205 | -0.1963 | +31.63% | 0.9351 | 0.9968 | -0.4223 | No |

### 6. Segments where a model loses to seasonal-naive

#### `lgbm_l1`
- **Zone groups:** none
- **Hour bands:** none
- **Folds:** `fold_1` (MAE `6.2895` vs SN `6.1718`, `-1.91%`)

#### `statsmodels_stl_arima`
- **Zone groups:** `sparse` (MAE `0.0535` vs SN `0.0532`, `-0.71%`)
- **Hour bands:** none
- **Hours of day:** `05:00` (MAE `2.4297` vs SN `1.9333`, `-25.68%`), `04:00` (MAE `2.2610` vs SN `2.0695`, `-9.25%`), `06:00` (MAE `3.0878` vs SN `3.0823`, `-0.18%`)
- **Folds:** `fold_2` (MAE `4.7175` vs SN `4.4725`, `-5.48%`)

#### `lgbm_poisson`
- **Zone groups:** `sparse` (MAE `0.0572` vs SN `0.0532`, `-7.69%`)
- **Hour bands:** none
- **Folds:** `fold_1` (MAE `6.3502` vs SN `6.1718`, `-2.89%`)

### 7. Hour-of-day comparison (`lgbm_l1` vs `seasonal_naive_168h`)

| segment | mae | sn_mae | mae_diff_vs_sn | mae_skill_pct_vs_sn | loses_to_sn |
|---|---|---|---|---|---|
| 00:00 | 6.3993 | 7.7155 | -1.3162 | +17.06% | No |
| 01:00 | 4.2530 | 5.6309 | -1.3779 | +24.47% | No |
| 02:00 | 2.6480 | 3.6871 | -1.0391 | +28.18% | No |
| 03:00 | 1.8842 | 2.6142 | -0.7299 | +27.92% | No |
| 04:00 | 1.5096 | 2.0695 | -0.5599 | +27.06% | No |
| 05:00 | 1.5050 | 1.9333 | -0.4283 | +22.15% | No |
| 06:00 | 2.4069 | 3.0823 | -0.6754 | +21.91% | No |
| 07:00 | 4.4311 | 5.5635 | -1.1323 | +20.35% | No |
| 08:00 | 5.3624 | 6.7562 | -1.3938 | +20.63% | No |
| 09:00 | 5.1801 | 6.2783 | -1.0982 | +17.49% | No |
| 10:00 | 5.0094 | 5.8022 | -0.7928 | +13.66% | No |
| 11:00 | 5.3230 | 5.7619 | -0.4388 | +7.62% | No |
| 12:00 | 5.2602 | 5.8872 | -0.6270 | +10.65% | No |
| 13:00 | 5.4263 | 6.0425 | -0.6162 | +10.20% | No |
| 14:00 | 6.1332 | 6.6125 | -0.4793 | +7.25% | No |
| 15:00 | 6.5326 | 7.1729 | -0.6403 | +8.93% | No |
| 16:00 | 6.1111 | 6.9953 | -0.8842 | +12.64% | No |
| 17:00 | 7.2834 | 8.4608 | -1.1774 | +13.92% | No |
| 18:00 | 7.9884 | 9.4237 | -1.4353 | +15.23% | No |
| 19:00 | 8.0013 | 9.2565 | -1.2551 | +13.56% | No |
| 20:00 | 7.5388 | 9.2007 | -1.6618 | +18.06% | No |
| 21:00 | 7.5987 | 9.6721 | -2.0734 | +21.44% | No |
| 22:00 | 7.7847 | 9.6699 | -1.8852 | +19.50% | No |
| 23:00 | 7.1537 | 9.1229 | -1.9692 | +21.59% | No |

### 8. Limitations

- Only 12 months of history (`2025-01`–`2025-12`) are available, so LightGBM sees few occurrences of each annual public holiday prior to `fold_1` (Labor Day).
- Sparse zones (`< 1,000` annualized trips) have extreme relative error ratios (`WAPE > 1.0`), so MAE must always be read alongside volume.
- TLC timestamps are naive local wall-clock time; `fold_3` immediately follows DST fall-back (`2025-11-02 01:00`).
- Full hour-of-day table for every model is stored in `reports/tables/evaluation_by_hour.csv` and the complete losing list in `reports/tables/evaluation_losing_segments.csv`.
