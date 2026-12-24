"""lfplocal: Localized preprocessing, spectral parameterization, and small-n inference for LFP."""

from lfplocal.filters import (
    decimate_polyphase,
    sos_highpass,
    fir_lowpass,
    cleanline_multitaper,
    iir_notch,
    cascade_frequency_response,
)
from lfplocal.artifacts import (
    robust_zscore_mad,
    detect_spikes_mad,
    detect_saturation_flatline,
    detect_rolling_mad_outliers,
    repair_gaps,
)
from lfplocal.pipeline import PipelineConfig, preprocess_chunk_v3, preprocess_recording_v3

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "PipelineConfig",
    "decimate_polyphase",
    "sos_highpass",
    "fir_lowpass",
    "cleanline_multitaper",
    "iir_notch",
    "cascade_frequency_response",
    "robust_zscore_mad",
    "detect_spikes_mad",
    "detect_saturation_flatline",
    "detect_rolling_mad_outliers",
    "repair_gaps",
    "preprocess_chunk_v3",
    "preprocess_recording_v3",
]
