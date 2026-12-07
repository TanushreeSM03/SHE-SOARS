"""
SheSoars - Audio Processing Pipeline
Integrates audio loading, noise reduction, normalization, and full feature extraction.
"""

from typing import Union, Tuple, Dict, Any
import io
import numpy as np

from audio_processing.preprocessing import load_audio, reduce_audio_noise, normalize_audio
from audio_processing.feature_extraction import (
    extract_audio_features,
    summarize_features,
    compute_mfcc,
    compute_mel_spectrogram,
    compute_spectral_features,
    compute_zero_crossing_rate,
    compute_energy
)


def process_audio(
    audio_input: Union[str, bytes, io.BytesIO],
    sr: int = 22050,
    duration: float = 10.0
) -> Dict[str, Any]:
    """
    Complete audio pipeline:
    1. Load raw audio
    2. Apply spectral noise reduction
    3. Peak normalize waveform
    4. Extract MFCC, Mel Spectrogram, Spectral Features, ZCR, Energy
    5. Aggregate scalar features

    Returns a comprehensive dict with both raw arrays and UI summary stats.
    """
    raw_y, sr = load_audio(audio_input, sr=sr, duration=duration)
    cleaned_y = reduce_audio_noise(raw_y, sr=sr)
    norm_y = normalize_audio(cleaned_y)

    mfcc, mel_spec, spectral, zcr, energy = extract_audio_features(norm_y, sr=sr)
    feature_summary = summarize_features(mfcc, mel_spec, spectral, zcr, energy)

    return {
        "raw_waveform": raw_y,
        "processed_waveform": norm_y,
        "sample_rate": sr,
        "duration_sec": len(norm_y) / float(sr),
        "mfcc": mfcc,
        "mel_spectrogram": mel_spec,
        "spectral_features": spectral,
        "zero_crossing_rate": zcr,
        "energy": energy,
        "feature_summary": feature_summary
    }
