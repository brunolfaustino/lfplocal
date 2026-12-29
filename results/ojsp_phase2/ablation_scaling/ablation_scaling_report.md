# Ablation, Sensitivity, SNR Sweep, Scaling & Calibration Report (Phase 2)

- Total wall time: **122.8 s**


## 1. Ablation Study (Median across 12 seeds)

| regime | variant | nrmse | corr | lsd_1_80_db | delta_rel_err_pct | beta_rel_err_pct | gamma_rel_err_pct | fooof_exponent_err | fooof_periodic_peak_err_hz | boundary_ratio |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| clean | full_ar_cleanline_ola0 | 0.0582 | 0.9983 | 0.0641 | 0.3249 | 0.0743 | 0.295 | 0.0004 | 0.0013 | 8.5341 |
| clean | full_ar_cleanline_ola50 | 0.0089 | 1.0 | 0.0653 | 0.0144 | 0.0144 | 0.2104 | 0.0 | 0.0 | 0.9549 |
| clean | no_line_removal | 0.0572 | 0.9984 | 0.0063 | 0.3092 | 0.0772 | 0.0864 | 0.0004 | 0.0013 | 8.5316 |
| clean | post_filter_despike | 0.0582 | 0.9983 | 0.0641 | 0.3249 | 0.0743 | 0.295 | 0.0004 | 0.0013 | 8.5341 |
| clean | swap_fir_bp_legacy | 0.264 | 0.9646 | 0.5865 | 43.4593 | 9.9161 | 9.911 | 0.106 | 0.0285 | 0.5335 |
| clean | swap_iir_notch | 0.0635 | 0.998 | 1.1008 | 0.4797 | 0.2054 | 4.0498 | 0.0083 | 0.0015 | 8.6954 |
| clean | swap_linear_repair | 0.0582 | 0.9983 | 0.0641 | 0.3249 | 0.0743 | 0.295 | 0.0004 | 0.0013 | 8.5341 |
| clean | swap_pchip_repair | 0.0582 | 0.9983 | 0.0641 | 0.3249 | 0.0743 | 0.295 | 0.0004 | 0.0013 | 8.5341 |
| line_emg | full_ar_cleanline_ola0 | 1.039 | 0.6924 | 10.0269 | 52.5836 | 52.9079 | 789.4387 | 0.1986 | 1.0914 | 10.8214 |
| line_emg | full_ar_cleanline_ola50 | 1.0224 | 0.6968 | 9.9629 | 52.4263 | 52.4326 | 784.1204 | 0.2067 | 1.0922 | 0.9388 |
| line_emg | no_line_removal | 1.6737 | 0.5114 | 11.197 | 74.4503 | 74.5792 | 1083.1811 | 0.2139 | 1.0911 | 3.7315 |
| line_emg | post_filter_despike | 1.1248 | 0.6641 | 10.4783 | 57.0041 | 57.0889 | 844.5409 | 0.0708 | 1.0687 | 10.8163 |
| line_emg | swap_fir_bp_legacy | 1.1585 | 0.6243 | 10.4837 | 76.889 | 55.9059 | 884.5807 | 0.4249 | 1.0705 | 6.3255 |
| line_emg | swap_iir_notch | 0.9926 | 0.7084 | 9.6044 | 50.2482 | 50.2983 | 752.6324 | 0.1992 | 1.0923 | 14.2296 |
| line_emg | swap_linear_repair | 1.0421 | 0.6918 | 10.0252 | 50.5114 | 49.481 | 729.2895 | 0.8772 | 1.0957 | 10.8219 |
| line_emg | swap_pchip_repair | 1.062 | 0.6844 | 10.0999 | 50.9745 | 49.736 | 728.5309 | 0.9291 | 1.1017 | 10.8205 |
| spikes_drift | full_ar_cleanline_ola0 | 0.1929 | 0.9812 | 0.1835 | 1.3549 | 0.472 | 0.9441 | 0.0079 | 0.0284 | 8.6315 |
| spikes_drift | full_ar_cleanline_ola50 | 0.1841 | 0.9829 | 0.1851 | 1.2013 | 0.4259 | 0.8368 | 0.0071 | 0.0283 | 0.9693 |
| spikes_drift | no_line_removal | 0.1927 | 0.9813 | 0.1625 | 1.3545 | 0.4686 | 0.7198 | 0.0079 | 0.0284 | 8.6284 |
| spikes_drift | post_filter_despike | 0.7934 | 0.784 | 7.6429 | 21.5319 | 25.6447 | 325.3746 | 0.9 | 1.0544 | 8.3999 |
| spikes_drift | swap_fir_bp_legacy | 0.8663 | 0.7279 | 7.6839 | 54.9136 | 21.0318 | 354.8594 | 0.9498 | 1.0499 | 0.5789 |
| spikes_drift | swap_iir_notch | 0.1943 | 0.9809 | 1.1327 | 1.4519 | 0.3454 | 3.9752 | 0.0054 | 0.0314 | 8.7981 |
| spikes_drift | swap_linear_repair | 0.1918 | 0.9815 | 0.1827 | 1.4242 | 0.4542 | 0.9603 | 0.0085 | 0.0349 | 8.6357 |
| spikes_drift | swap_pchip_repair | 0.1919 | 0.9814 | 0.1804 | 1.4954 | 0.4647 | 0.9851 | 0.0079 | 0.0345 | 8.6358 |


## 2. Hyperparameter Sensitivity (spikes_drift, 8 seeds)

| param | value | nrmse | lsd_1_80_db | beta_rel_err_pct | fooof_exponent_err |
| --- | --- | --- | --- | --- | --- |
| ar_order | 4.0 | 0.1857 | 0.1804 | 0.4464 | 0.0087 |
| ar_order | 8.0 | 0.1855 | 0.1812 | 0.453 | 0.0089 |
| ar_order | 16.0 | 0.1855 | 0.1841 | 0.4675 | 0.0082 |
| ar_order | 32.0 | 0.1855 | 0.1853 | 0.459 | 0.0075 |
| chunk_sec | 15.0 | 0.2017 | 0.1806 | 0.4065 | 0.0089 |
| chunk_sec | 30.0 | 0.1838 | 0.1848 | 0.4258 | 0.0094 |
| chunk_sec | 60.0 | 0.1855 | 0.1841 | 0.4675 | 0.0082 |
| chunk_sec | 120.0 | 0.1794 | 0.1844 | 0.4855 | 0.0084 |
| pre_spike_thr_mad | 4.0 | 0.1872 | 0.1836 | 0.4585 | 0.0098 |
| pre_spike_thr_mad | 5.0 | 0.1855 | 0.1841 | 0.4675 | 0.0082 |
| pre_spike_thr_mad | 6.0 | 0.1855 | 0.1841 | 0.4675 | 0.0082 |
| pre_spike_thr_mad | 8.0 | 0.1855 | 0.1841 | 0.4675 | 0.0082 |
| target_fs_hz | 250.0 | 0.1824 | 0.5585 | 0.3365 | 0.018 |
| target_fs_hz | 500.0 | 0.1941 | 0.3873 | 0.3775 | 0.0039 |
| target_fs_hz | 1000.0 | 0.1855 | 0.1841 | 0.4675 | 0.0082 |
| target_fs_hz | 2048.0 | 0.2081 | 0.5241 | 0.2939 | 0.0032 |


## 3. Critical Spike Density & Amplitude Sweep (8 seeds)

| sweep | level | method | nrmse | lsd_1_80_db | beta_rel_err_pct | fooof_exponent_err | fooof_periodic_peak_err_hz |
| --- | --- | --- | --- | --- | --- | --- | --- |
| spike_amp_sd | 5.0 | conv_fir_v2 | 0.2688 | 1.2594 | 10.8778 | 0.1051 | 0.0323 |
| spike_amp_sd | 5.0 | lfplocal | 0.0253 | 0.0573 | 0.0335 | 0.0051 | 0.0071 |
| spike_amp_sd | 5.0 | swt_bayes | 0.0197 | 0.1429 | 0.2048 | 0.0012 | 0.0031 |
| spike_amp_sd | 5.0 | whole_sos_iir | 0.06 | 1.75 | 1.535 | 0.0062 | 0.0041 |
| spike_amp_sd | 10.0 | conv_fir_v2 | 0.2703 | 1.2505 | 10.7788 | 0.1119 | 0.0253 |
| spike_amp_sd | 10.0 | lfplocal | 0.0236 | 0.0452 | 0.0141 | 0.004 | 0.007 |
| spike_amp_sd | 10.0 | swt_bayes | 0.0351 | 0.128 | 0.1415 | 0.0119 | 0.0052 |
| spike_amp_sd | 10.0 | whole_sos_iir | 0.066 | 1.7218 | 1.4682 | 0.0022 | 0.0068 |
| spike_amp_sd | 20.0 | conv_fir_v2 | 0.2764 | 1.1662 | 10.5812 | 0.1318 | 0.0133 |
| spike_amp_sd | 20.0 | lfplocal | 0.0259 | 0.0589 | 0.0584 | 0.0041 | 0.0024 |
| spike_amp_sd | 20.0 | swt_bayes | 0.0683 | 0.2227 | 0.1018 | 0.0346 | 0.0181 |
| spike_amp_sd | 20.0 | whole_sos_iir | 0.0851 | 1.6134 | 1.3653 | 0.0269 | 0.0213 |
| spike_amp_sd | 40.0 | conv_fir_v2 | 0.2953 | 1.1541 | 9.9091 | 0.2091 | 0.0443 |
| spike_amp_sd | 40.0 | lfplocal | 0.0286 | 0.0583 | 0.0665 | 0.0056 | 0.0093 |
| spike_amp_sd | 40.0 | swt_bayes | 0.1356 | 0.8197 | 1.0931 | 0.2433 | 0.0129 |
| spike_amp_sd | 40.0 | whole_sos_iir | 0.138 | 1.4071 | 0.5781 | 0.1481 | 0.0202 |
| spike_count | 0.0 | conv_fir_v2 | 0.2664 | 1.2408 | 10.4097 | 0.1017 | 0.0328 |
| spike_count | 0.0 | lfplocal | 0.0082 | 0.0436 | 0.0095 | 0.0 | 0.0 |
| spike_count | 0.0 | swt_bayes | 0.0101 | 0.1604 | 0.2422 | 0.0017 | 0.0005 |
| spike_count | 0.0 | whole_sos_iir | 0.0621 | 1.7504 | 1.5889 | 0.0088 | 0.0037 |
| spike_count | 5.0 | conv_fir_v2 | 0.2687 | 1.2059 | 10.3093 | 0.1144 | 0.0218 |
| spike_count | 5.0 | lfplocal | 0.0181 | 0.0506 | 0.032 | 0.002 | 0.0035 |
| spike_count | 5.0 | swt_bayes | 0.0407 | 0.1275 | 0.0905 | 0.012 | 0.0104 |
| spike_count | 5.0 | whole_sos_iir | 0.0717 | 1.7048 | 1.4845 | 0.0047 | 0.0154 |
| spike_count | 15.0 | conv_fir_v2 | 0.2743 | 1.1801 | 10.0465 | 0.13 | 0.025 |
| spike_count | 15.0 | lfplocal | 0.0264 | 0.058 | 0.0296 | 0.0031 | 0.0077 |
| spike_count | 15.0 | swt_bayes | 0.0687 | 0.1948 | 0.1411 | 0.0453 | 0.0283 |
| spike_count | 15.0 | whole_sos_iir | 0.0878 | 1.621 | 1.3005 | 0.033 | 0.0294 |
| spike_count | 30.0 | conv_fir_v2 | 0.2821 | 1.1235 | 9.6618 | 0.1554 | 0.0386 |
| spike_count | 30.0 | lfplocal | 0.0332 | 0.0732 | 0.0541 | 0.0045 | 0.0124 |
| spike_count | 30.0 | swt_bayes | 0.0963 | 0.3871 | 0.4269 | 0.1092 | 0.01 |
| spike_count | 30.0 | whole_sos_iir | 0.1081 | 1.5328 | 1.094 | 0.0638 | 0.0115 |
| spike_count | 60.0 | conv_fir_v2 | 0.297 | 1.1726 | 8.7872 | 0.2228 | 0.0582 |
| spike_count | 60.0 | lfplocal | 0.0491 | 0.1019 | 0.1245 | 0.0223 | 0.017 |
| spike_count | 60.0 | swt_bayes | 0.1367 | 0.8105 | 1.2702 | 0.1869 | 1.1449 |
| spike_count | 60.0 | whole_sos_iir | 0.1397 | 1.3789 | 0.4641 | 0.173 | 0.5653 |


## 4. Computational Scaling, Peak RAM & Causal Streaming Latency

| mode | duration_min | n_channels | runtime_s | ms_per_min | peak_ram_mb | algo_lookahead_ms | beta_gd_ms |
| --- | --- | --- | --- | --- | --- | --- | --- |
| duration_1ch | 1 | 1 | 0.07 | 69.513 | 5.457 | 30000.0 | 0.0 |
| duration_1ch | 5 | 1 | 0.328 | 65.553 | 9.353 | 30000.0 | 0.0 |
| duration_1ch | 15 | 1 | 0.942 | 62.802 | 21.472 | 30000.0 | 0.0 |
| duration_1ch | 30 | 1 | 1.909 | 63.627 | 42.939 | 30000.0 | 0.0 |
| duration_1ch | 60 | 1 | 3.841 | 64.022 | 85.875 | 30000.0 | 0.0 |
| channels_1min | 1 | 1 | 0.064 | 63.592 | 5.456 | 30000.0 | 0.0 |
| channels_1min | 1 | 4 | 0.257 | 257.444 | 5.458 | 30000.0 | 0.0 |
| channels_1min | 1 | 8 | 0.518 | 517.761 | 5.458 | 30000.0 | 0.0 |
| channels_1min | 1 | 16 | 1.026 | 1025.59 | 5.458 | 30000.0 | 0.0 |
| channels_1min | 1 | 32 | 2.052 | 2052.107 | 5.459 | 30000.0 | 0.0 |
| causal_streaming_1min | 1 | 1 | 2.498 | 2497.874 | 8.308 | 0.0 | 6.287 |


## 5. Synthetic Generator Calibration vs Real Data

- `chi`: Bodleian median=1.074 vs Synthetic median=1.522 (KS D=0.546, p=0.000)
- `beta_peak_hz`: Bodleian median=22.508 vs Synthetic median=20.131 (KS D=0.182, p=0.375)
- `beta_rel`: Bodleian median=0.200 vs Synthetic median=0.653 (KS D=0.821, p=0.000)

