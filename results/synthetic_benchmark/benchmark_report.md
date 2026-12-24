# Synthetic Ground-Truth STN-LFP Benchmark Report

Seeds per regime: 12

## 1. Preprocessing Comparison (Median Errors vs Ground Truth)

| regime | method | delta_err_med | beta_err_med | gamma_err_med | peak_err_hz_med | pac_err_z_med | clean_delta_err_med | clean_beta_err_med | runtime_ms_min |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| clean | v3_ola50_cleanline | 0.007 | 0.009 | 0.149 | 0.556 | 0.514 | 0.007 | 0.007 | 95.776 |
| clean | wavelet_bayes | 0.5 | 0.034 | 2.122 | 0.039 | 1.19 | 0.406 | 0.173 | 25.484 |
| clean | v3_ar_cleanline | 0.31 | 0.04 | 0.213 | 0.866 | 0.519 | 0.257 | 0.051 | 58.353 |
| clean | v3_masked_cleanline | 0.31 | 0.04 | 0.213 | 0.866 | 0.519 | 0.257 | 0.051 | 57.423 |
| clean | v3_notch_linear | 0.576 | 0.092 | 3.344 | 0.556 | 4.477 | 0.441 | 0.21 | 43.387 |
| clean | whole_sos_iir | 15.306 | 1.095 | 28.876 | 0.381 | 3.169 | 14.358 | 0.646 | 2.24 |
| clean | hampel_cleanline | 14.641 | 3.605 | 2.119 | 0.042 | 13.369 | 14.277 | 3.642 | 46.189 |
| clean | whole_fir_v2 | 44.001 | 8.65 | 3.576 | 0.384 | 4.428 | 42.976 | 8.769 | 17.686 |
| clean | cbeb_v2_chunk | 44.112 | 8.694 | 3.422 | 0.384 | 4.454 | 42.986 | 8.789 | 20.373 |
| dbs_130hz | v3_ola50_cleanline | 0.182 | 0.088 | 1.339 | 0.174 | 4.722 | 0.422 | 0.088 | 109.79 |
| dbs_130hz | v3_ar_cleanline | 0.505 | 0.092 | 1.372 | 0.173 | 4.714 | 0.587 | 0.118 | 65.727 |
| dbs_130hz | v3_masked_cleanline | 0.505 | 0.092 | 1.372 | 0.173 | 5.998 | 0.587 | 0.118 | 65.896 |
| dbs_130hz | v3_notch_linear | 0.567 | 0.156 | 1.95 | 0.174 | 6.429 | 0.753 | 0.101 | 47.67 |
| dbs_130hz | whole_sos_iir | 14.118 | 0.456 | 27.137 | 0.367 | 7.551 | 14.557 | 0.883 | 3.585 |
| dbs_130hz | v3_parrm_native | 10.04 | 1.642 | 5.652 | 0.853 | 3.591 | 10.58 | 1.69 | 78.52 |
| dbs_130hz | template_sub_lp | 9.99 | 2.674 | 5.795 | 0.377 | 41.042 | 11.678 | 2.847 | 18.735 |
| dbs_130hz | parrm_only_lp | 27.95 | 2.707 | 31.88 | 0.375 | 7.947 | 27.904 | 3.108 | 16.349 |
| dbs_130hz | wavelet_bayes | 2.495 | 2.782 | 51.921 | 0.021 | 68.359 | 2.007 | 2.745 | 30.362 |
| dbs_130hz | cbeb_v2_chunk | 43.016 | 8.45 | 5.196 | 0.367 | 6.093 | 44.06 | 8.921 | 22.9 |
| dbs_130hz | whole_fir_v2 | 42.992 | 8.453 | 5.217 | 0.367 | 5.779 | 44.062 | 8.92 | 20.116 |
| dbs_130hz | hampel_cleanline | 3.109 | 13.321 | 169.851 | 0.03 | 69.068 | 2.534 | 13.226 | 53.108 |
| line_emg | whole_fir_v2 | 33.392 | 16.716 | 237.866 | 0.358 | 72.934 | 43.0 | 8.812 | 19.059 |
| line_emg | cbeb_v2_chunk | 60.553 | 34.479 | 722.267 | 0.412 | 83.078 | 42.988 | 8.788 | 21.345 |
| line_emg | v3_masked_cleanline | 35.439 | 35.039 | 611.998 | 0.081 | 91.147 | 1.382 | 0.332 | 62.903 |
| line_emg | v3_notch_linear | 47.567 | 47.12 | 852.16 | 0.027 | 88.71 | 1.614 | 0.208 | 45.147 |
| line_emg | whole_sos_iir | 41.157 | 48.426 | 909.032 | 0.381 | 94.056 | 14.474 | 0.635 | 2.289 |
| line_emg | v3_ola50_cleanline | 52.45 | 52.028 | 985.107 | 0.06 | 91.965 | 0.634 | 0.149 | 104.922 |
| line_emg | v3_ar_cleanline | 52.091 | 52.588 | 994.841 | 0.065 | 92.528 | 1.382 | 0.332 | 62.54 |
| line_emg | wavelet_bayes | 55.666 | 56.637 | 1065.794 | 0.039 | 95.486 | 1.388 | 0.326 | 28.313 |
| line_emg | hampel_cleanline | 55.596 | 56.759 | 1067.414 | 0.039 | 95.516 | 1.506 | 0.404 | 49.814 |
| spikes_drift | v3_ar_cleanline | 0.917 | 0.207 | 1.065 | 0.197 | 11.045 | 0.258 | 0.052 | 59.783 |
| spikes_drift | v3_ola50_cleanline | 0.92 | 0.253 | 0.78 | 0.196 | 11.101 | 0.009 | 0.006 | 99.434 |
| spikes_drift | v3_notch_linear | 0.959 | 0.29 | 4.242 | 0.204 | 11.281 | 0.44 | 0.21 | 43.693 |
| spikes_drift | v3_masked_cleanline | 1.021 | 0.341 | 0.898 | 0.185 | 11.256 | 0.258 | 0.052 | 58.622 |
| spikes_drift | whole_fir_v2 | 16.7 | 3.685 | 12.583 | 0.422 | 16.895 | 42.991 | 8.809 | 18.145 |
| spikes_drift | cbeb_v2_chunk | 28.381 | 6.13 | 60.126 | 0.418 | 44.069 | 42.979 | 8.787 | 20.55 |
| spikes_drift | whole_sos_iir | 8.282 | 23.691 | 280.694 | 0.354 | 81.713 | 14.358 | 0.646 | 2.304 |
| spikes_drift | wavelet_bayes | 18.103 | 26.207 | 405.431 | 0.041 | 82.074 | 0.405 | 0.172 | 25.77 |
| spikes_drift | hampel_cleanline | 13.305 | 30.338 | 439.812 | 0.051 | 86.936 | 13.977 | 3.504 | 45.874 |


## 2. 1/f Slope Stress Test on Beta Peak Frequency (True f_beta = 21.3 Hz)

| true_exponent | estimator | bias_hz_med | abs_err_hz_med | abs_err_hz_p90 | exp_abs_err_med |
| --- | --- | --- | --- | --- | --- |
| 0.8 | fooof_periodic | 0.041 | 0.08 | 0.778 | 0.021 |
| 0.8 | irasa_oscillatory | 0.05 | 0.865 | 1.354 | 0.031 |
| 0.8 | multitaper_parabolic | -0.007 | 0.123 | 0.188 | nan |
| 0.8 | welch_argmax_0p5hz | -0.3 | 0.3 | 0.8 | nan |
| 1.5 | fooof_periodic | -0.936 | 0.963 | 1.175 | 0.034 |
| 1.5 | irasa_oscillatory | -0.41 | 0.829 | 1.167 | 0.049 |
| 1.5 | multitaper_parabolic | 0.008 | 0.101 | 0.183 | nan |
| 1.5 | welch_argmax_0p5hz | -0.3 | 0.3 | 0.8 | nan |
| 2.2 | fooof_periodic | 0.146 | 0.272 | 1.022 | 0.026 |
| 2.2 | irasa_oscillatory | -0.409 | 0.81 | 1.158 | 0.1 |
| 2.2 | multitaper_parabolic | 0.019 | 0.095 | 0.185 | nan |
| 2.2 | welch_argmax_0p5hz | -0.3 | 0.3 | 0.8 | nan |
| 3.0 | fooof_periodic | 0.434 | 0.434 | 0.482 | 0.67 |
| 3.0 | irasa_oscillatory | -0.409 | 0.804 | 1.153 | 0.18 |
| 3.0 | multitaper_parabolic | 0.019 | 0.092 | 0.17 | nan |
| 3.0 | welch_argmax_0p5hz | -0.3 | 0.3 | 0.8 | nan |