# Bodleian/BNDU Empirical Analysis Report (IEEE TNSRE)

## 1. Signal Quality & Harmonic-Excluded SNR

| cohort | state | snr_physiological_db | snr_harmonic_excluded_db | drift_pct | emg_ratio_35_80_over_1_80 | masked_pct_median |
| --- | --- | --- | --- | --- | --- | --- |
| DBS | OFF | 4.67 | 6.0 | 1.56 | 0.08 | 0.03 |
| DBS | ON | -29.44 | -6.02 | 3.44 | 0.06 | 0.11 |
| Medication | OFF | 3.82 | 5.66 | 0.39 | 0.09 | 0.04 |
| Medication | ON | -19.91 | -14.64 | 0.23 | 0.21 | 0.25 |


## 2. Real DBS-ON Native-Rate PARRM Ablation

Real DBS-ON PARRM ablation (n=26): median |Delta beta_rel| = 0.01475, median |Delta gamma_rel| = 0.01321, median |Delta periodic_peak_Hz| = 0.283 Hz


## 3. Within-Cohort Effects (v3 Pipeline + 1/f + Sub-bands + Hierarchical Inference)

| family | cohort | metric | unit | n_pairs | effect | bca_lo | bca_hi | cluster_ci_lo | cluster_ci_hi | p_perm | q_perm | p_cluster_perm | lmm_p |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cbeb8 | Medication | delta_rel_power | pct | 29 | 33.0495 | 6.9512 | 81.0835 | 6.9512 | 134.6932 | 0.0019 | 0.0076 | 0.02 | 0.0101 |
| cbeb8 | Medication | theta_rel_power | pct | 29 | 17.0844 | -9.2109 | 29.9675 | -7.4551 | 36.7727 | 0.2033 | 0.279 | 0.2479 | 0.8267 |
| cbeb8 | Medication | alpha_rel_power | pct | 29 | -13.7675 | -40.827 | 9.022 | -40.827 | 12.7887 | 0.2093 | 0.279 | 0.2552 | 0.4724 |
| cbeb8 | Medication | beta_rel_power | pct | 29 | -36.4736 | -57.503 | -2.2493 | -60.733 | 16.5289 | 0.0411 | 0.1096 | 0.1143 | 0.0889 |
| cbeb8 | Medication | gamma_rel_power | pct | 29 | -30.8666 | -61.5153 | -16.6015 | -61.5153 | 5.6836 | 0.0013 | 0.0076 | 0.0123 | 0.1641 |
| cbeb8 | Medication | beta_peak_freq_hz | abs | 29 | 0.0 | -0.4438 | -0.4438 | 0.0 | 0.1151 | 1.0 | 1.0 | 1.0 | 1.0 |
| cbeb8 | Medication | beta_peak_rel_power | pct | 29 | 3.7043 | -1.5414 | 12.2656 | -1.5414 | 14.0124 | 0.1374 | 0.2748 | 0.2154 | 1.0 |
| cbeb8 | Medication | pac_beta_gamma_z | abs | 29 | -0.1129 | -0.8872 | 0.1557 | -0.7156 | 0.1789 | 0.702 | 0.8023 | 0.6938 | 1.0 |
| cbeb8 | DBS | delta_rel_power | pct | 26 | 51.7308 | 17.1068 | 157.0954 | 21.6422 | 157.0954 | 0.001 | 0.004 | nan | nan |
| cbeb8 | DBS | theta_rel_power | pct | 26 | -17.1432 | -36.9048 | 40.6221 | -33.6582 | 26.2716 | 0.4776 | 0.4796 | nan | nan |
| cbeb8 | DBS | alpha_rel_power | pct | 26 | -20.8736 | -41.5797 | 5.4782 | -38.7259 | 12.323 | 0.1877 | 0.2502 | nan | nan |
| cbeb8 | DBS | beta_rel_power | pct | 26 | -63.098 | -83.5346 | -44.241 | -83.5346 | -44.241 | 0.0004 | 0.0032 | nan | nan |
| cbeb8 | DBS | gamma_rel_power | pct | 26 | -49.5188 | -69.4694 | -22.5356 | -67.4081 | -22.5017 | 0.0425 | 0.068 | nan | nan |
| cbeb8 | DBS | beta_peak_freq_hz | abs | 26 | -1.8382 | -7.8837 | 0.0 | -7.054 | 0.0 | 0.015 | 0.03 | nan | nan |
| cbeb8 | DBS | beta_peak_rel_power | pct | 26 | 27.6348 | 17.8295 | 35.3828 | 19.1303 | 36.0298 | 0.0043 | 0.0115 | nan | nan |
| cbeb8 | DBS | pac_beta_gamma_z | abs | 26 | -0.4469 | -2.6218 | 0.5513 | -2.6038 | 0.5259 | 0.4796 | 0.4796 | nan | nan |
| aperiodic8 | Medication | aperiodic_exponent | abs | 29 | 0.114 | -0.0069 | 0.2167 | -0.0069 | 0.3025 | 0.0754 | 0.1005 | 0.1434 | 0.0265 |
| aperiodic8 | Medication | periodic_beta_power | pct | 29 | -16.946 | -55.983 | -5.9444 | -55.983 | -4.7499 | 0.0424 | 0.0678 | 0.0862 | 0.0067 |
| aperiodic8 | Medication | periodic_low_beta_power | pct | 29 | -44.14 | -74.4725 | -10.7976 | -74.4081 | -9.0646 | 0.0206 | 0.0678 | 0.0496 | 0.0015 |
| aperiodic8 | Medication | periodic_high_beta_power | pct | 29 | -8.5804 | -38.2427 | 8.7023 | -38.2427 | 13.878 | 0.042 | 0.0678 | 0.0964 | 0.0218 |
| aperiodic8 | Medication | periodic_beta_peak_freq_hz | abs | 29 | -0.1661 | -0.5274 | 1.5978 | -0.2367 | 1.7373 | 0.7047 | 0.8054 | 0.7389 | 0.0576 |
| aperiodic8 | Medication | low_beta_rel_power | pct | 29 | -39.2924 | -65.4771 | -5.876 | -65.4804 | 18.8474 | 0.0199 | 0.0678 | 0.0595 | 1.0 |
| aperiodic8 | Medication | high_beta_rel_power | pct | 29 | -17.9852 | -58.9874 | 9.9823 | -58.9874 | 32.2348 | 0.04 | 0.0678 | 0.1284 | 0.0386 |
| aperiodic8 | Medication | pac_lowbeta_gamma_z | abs | 29 | -0.0214 | -0.2075 | 0.3968 | -0.1969 | 0.3968 | 1.0 | 1.0 | 1.0 | 1.0 |
| aperiodic8 | DBS | aperiodic_exponent | abs | 26 | 0.6431 | 0.5283 | 0.8608 | 0.5533 | 0.8473 | 0.0058 | 0.0155 | nan | nan |
| aperiodic8 | DBS | periodic_beta_power | pct | 26 | -55.1306 | -80.5522 | -22.9611 | -80.5522 | -22.9611 | 0.0173 | 0.0323 | nan | nan |
| aperiodic8 | DBS | periodic_low_beta_power | pct | 26 | -55.6967 | -91.6444 | -29.9832 | -91.3731 | -25.4361 | 0.0376 | 0.0501 | nan | nan |
| aperiodic8 | DBS | periodic_high_beta_power | pct | 26 | -51.4644 | -75.463 | -11.0753 | -72.8672 | -11.0753 | 0.0202 | 0.0323 | nan | nan |
| aperiodic8 | DBS | periodic_beta_peak_freq_hz | abs | 26 | 0.3271 | -1.7174 | 1.2364 | -1.1128 | 1.2758 | 0.7377 | 0.7377 | nan | nan |
| aperiodic8 | DBS | low_beta_rel_power | pct | 26 | -59.7013 | -77.709 | -40.4185 | -76.5494 | -41.0468 | 0.0046 | 0.0155 | nan | nan |
| aperiodic8 | DBS | high_beta_rel_power | pct | 26 | -66.5085 | -78.9407 | -55.96 | -78.8506 | -60.9613 | 0.0015 | 0.012 | nan | nan |
| aperiodic8 | DBS | pac_lowbeta_gamma_z | abs | 26 | -0.5466 | -1.635 | 0.6578 | -1.0816 | 0.5794 | 0.4805 | 0.5491 | nan | nan |
| irasa2 | Medication | irasa_exponent | abs | 29 | 0.2786 | 0.0442 | 0.448 | -0.018 | 0.5128 | 0.002 | 0.004 | 0.0271 | 0.0126 |
| irasa2 | Medication | irasa_beta_peak_freq_hz | abs | 29 | -0.0747 | -1.4597 | 0.7986 | -1.0923 | 0.7986 | 0.8499 | 0.8499 | 0.8556 | 1.0 |
| irasa2 | DBS | irasa_exponent | abs | 26 | 0.566 | 0.2711 | 0.7106 | 0.2754 | 0.7013 | 0.0156 | 0.0312 | nan | nan |
| irasa2 | DBS | irasa_beta_peak_freq_hz | abs | 26 | -0.0426 | -1.8764 | 2.7847 | -1.8226 | 2.7847 | 1.0 | 1.0 | nan | nan |


## 4. Between-Cohort Contrasts (Med Delta - DBS Delta)

| family | metric | med_delta_median | dbs_delta_median | diff_med_minus_dbs | bca_lo | bca_hi | cluster_k4_lo | cluster_k4_hi | p_perm | q_perm |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cbeb8 | delta_rel_power | 0.1245 | 0.212 | -0.0875 | -0.2643 | 0.0643 | -0.2519 | 0.0866 | 0.3354 | 0.5366 |
| cbeb8 | theta_rel_power | 0.0182 | -0.0174 | 0.0356 | -0.0158 | 0.0814 | -0.0289 | 0.0709 | 0.1456 | 0.2912 |
| cbeb8 | alpha_rel_power | -0.0184 | -0.0147 | -0.0037 | -0.031 | 0.0303 | -0.0379 | 0.0306 | 0.8314 | 0.8314 |
| cbeb8 | beta_rel_power | -0.0548 | -0.1515 | 0.0968 | -0.0254 | 0.2101 | -0.0437 | 0.2103 | 0.074 | 0.1973 |
| cbeb8 | gamma_rel_power | -0.0501 | -0.029 | -0.0212 | -0.0632 | 0.0342 | -0.0656 | 0.0404 | 0.47 | 0.5987 |
| cbeb8 | beta_peak_freq_hz | 0.0 | -1.8382 | 1.8382 | 0.0 | 6.4375 | 0.0 | 7.054 | 0.0012 | 0.0048 |
| cbeb8 | beta_peak_rel_power | 0.066 | 0.4774 | -0.4114 | -0.6448 | -0.2231 | -0.5354 | -0.1437 | 0.0003 | 0.0024 |
| cbeb8 | pac_beta_gamma_z | -0.1129 | -0.4469 | 0.334 | -0.9567 | 2.5269 | -0.893 | 2.4938 | 0.5238 | 0.5987 |
| aperiodic8 | aperiodic_exponent | 0.114 | 0.6431 | -0.529 | -0.8223 | -0.3786 | -0.7735 | -0.3311 | 0.0002 | 0.0016 |
| aperiodic8 | periodic_beta_power | -0.5686 | -1.4603 | 0.8918 | -0.6886 | 3.7274 | -0.7218 | 3.7009 | 0.2523 | 0.4036 |
| aperiodic8 | periodic_low_beta_power | -0.5108 | -0.2404 | -0.2704 | -1.235 | 0.606 | -1.0962 | 0.9319 | 0.5348 | 0.6113 |
| aperiodic8 | periodic_high_beta_power | -0.3026 | -0.7495 | 0.4469 | -0.4838 | 1.9855 | -0.2483 | 2.2318 | 0.1978 | 0.3956 |
| aperiodic8 | periodic_beta_peak_freq_hz | -0.1661 | 0.3271 | -0.4931 | -1.8094 | 1.4027 | -1.4171 | 2.255 | 0.4857 | 0.6113 |
| aperiodic8 | low_beta_rel_power | -0.0396 | -0.0433 | 0.0037 | -0.0451 | 0.0561 | -0.042 | 0.0732 | 0.8928 | 0.8928 |
| aperiodic8 | high_beta_rel_power | -0.0278 | -0.059 | 0.0312 | -0.021 | 0.0979 | -0.0165 | 0.1138 | 0.1242 | 0.3956 |
| aperiodic8 | pac_lowbeta_gamma_z | -0.0214 | -0.5466 | 0.5252 | -1.1519 | 1.4214 | -0.886 | 1.5402 | 0.1587 | 0.3956 |
| irasa2 | irasa_exponent | 0.2786 | 0.566 | -0.2874 | -0.5451 | 0.0595 | -0.5896 | 0.118 | 0.0894 | 0.1788 |
| irasa2 | irasa_beta_peak_freq_hz | -0.0747 | -0.0426 | -0.032 | -3.1061 | 1.9905 | -2.8664 | 1.8211 | 0.9686 | 0.9686 |


## 5. Medication ON Temporal Trajectory (Pharmacokinetic Onset vs Duration)

| time_bin | n_hemispheres | n_subjects | beta_rel_pct_med | beta_rel_ci_lo | beta_rel_ci_hi | beta_rel_p_perm | periodic_beta_pct_med | periodic_beta_ci_lo | periodic_beta_ci_hi | delta_exp_med | delta_pac_z_med |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0-3 min | 29 | 16 | -37.75 | -64.069 | -8.285 | 0.079 | -25.762 | -53.931 | -5.944 | 0.158 | 0.252 |
| 3-6 min | 26 | 15 | -52.019 | -65.317 | -3.448 | 0.04 | -39.312 | -64.274 | -1.247 | -0.013 | 0.122 |
| 6-12 min | 21 | 13 | -55.365 | -71.121 | -40.167 | 0.125 | -33.522 | -55.228 | -20.324 | 0.254 | 0.649 |
| 12-24 min | 20 | 12 | -49.235 | -66.511 | -10.959 | 0.13 | -23.11 | -54.372 | -8.853 | 0.325 | -0.375 |
| >24 min | 15 | 11 | 19.372 | -61.984 | 85.054 | 0.784 | -11.111 | -41.48 | 24.259 | -0.038 | -0.876 |