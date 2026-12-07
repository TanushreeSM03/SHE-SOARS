"""
SheSoars - Audio Feature Extraction Module
Extracts MFCCs, Mel Spectrogram, Spectral Features, Zero Crossing Rate, and Energy (RMS).
"""

from typing import Dict, Any, Tuple
import numpy as np
import librosa


def compute_mfcc(y: np.ndarray, sr: int = 22050, n_mfcc: int = 13) -> np.ndarray:
    """
    Compute Mel-Frequency Cepstral Coefficients (MFCCs).
    """
    return librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)


def compute_mel_spectrogram(
    y: np.ndarray,
    sr: int = 22050,
    n_mels: int = 128,
    n_fft: int = 2048,
    hop_length: int = 512
) -> np.ndarray:
    """
    Compute log-amplitude Mel Spectrogram (in dB).
    """
    mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=n_mels, n_fft=n_fft, hop_length=hop_length)
    mel_db = librosa.power_to_db(mel, ref=np.max)
    return mel_db


def compute_spectral_features(y: np.ndarray, sr: int = 22050) -> Dict[str, np.ndarray]:
    """
    Compute spectral centroid, bandwidth, rolloff, and flatness across time frames.
    """
    centroid = librosa.feature.spectral_centroid(y=y, sr=sr)
    bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=sr)
    rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr, roll_percent=0.85)
    flatness = librosa.feature.spectral_flatness(y=y)

    return {
        "centroid": centroid,
        "bandwidth": bandwidth,
        "rolloff": rolloff,
        "flatness": flatness
    }


def compute_zero_crossing_rate(y: np.ndarray) -> np.ndarray:
    """
    Compute Zero Crossing Rate (ZCR) across time frames.
    High ZCR often corresponds to high-frequency rain patter or wind friction.
    """
    return librosa.feature.zero_crossing_rate(y)


def compute_energy(y: np.ndarray) -> np.ndarray:
    """
    Compute Root Mean Square (RMS) energy across frames.
    """
    return librosa.feature.rms(y=y)


def extract_audio_features(
    y: np.ndarray,
    sr: int = 22050
) -> Tuple[np.ndarray, np.ndarray, Dict[str, np.ndarray], np.ndarray, np.ndarray]:
    """
    Extract all primary audio features as requested:
    Returns:
        mfcc: (13, T) array
        mel_spectrogram: (128, T) dB Mel spectrogram
        spectral_features: Dict with centroid, bandwidth, rolloff, flatness arrays
        zero_crossing_rate: (1, T) array
        energy: (1, T) RMS energy array
    """
    if y is None or len(y) == 0:
        raise ValueError("Cannot extract features from empty audio.")

    mfcc = compute_mfcc(y, sr=sr, n_mfcc=13)
    mel_spec = compute_mel_spectrogram(y, sr=sr, n_mels=128)
    spectral = compute_spectral_features(y, sr=sr)
    zcr = compute_zero_crossing_rate(y)
    energy = compute_energy(y)

    return mfcc, mel_spec, spectral, zcr, energy


def summarize_features(
    mfcc: np.ndarray,
    mel_spec: np.ndarray,
    spectral: Dict[str, np.ndarray],
    zcr: np.ndarray,
    energy: np.ndarray
) -> Dict[str, float]:
    """
    Produce scalar aggregates (means and variances) suitable for model vector input
    and UI summary tables.
    """
    summary = {
        "mfcc_mean_1": float(np.mean(mfcc[0])),
        "mfcc_mean_2": float(np.mean(mfcc[1])),
        "mfcc_mean_3": float(np.mean(mfcc[2])),
        "spectral_centroid_mean": float(np.mean(spectral["centroid"])),
        "spectral_bandwidth_mean": float(np.mean(spectral["bandwidth"])),
        "spectral_rolloff_mean": float(np.mean(spectral["rolloff"])),
        "spectral_flatness_mean": float(np.mean(spectral["flatness"])),
        "zcr_mean": float(np.mean(zcr)),
        "rms_energy_mean": float(np.mean(energy)),
        "rms_energy_max": float(np.max(energy)),
        "rms_energy_std": float(np.std(energy))
    }
    return summary
