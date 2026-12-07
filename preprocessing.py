"""
SheSoars - Audio Preprocessing Module
Loads audio using Librosa/soundfile, handles resample, noise reduction, and normalization.
"""

from typing import Union, Tuple
import io
import numpy as np
import librosa
import soundfile as sf


def load_audio(
    audio_input: Union[str, bytes, io.BytesIO],
    sr: int = 22050,
    duration: float = 10.0
) -> Tuple[np.ndarray, int]:
    """
    Load an audio file from a path or raw bytes into a mono float32 numpy array.
    Truncates or pads to a reasonable duration for reliable processing.
    """
    try:
        if isinstance(audio_input, np.ndarray):
            y = audio_input
            if y.ndim > 1:
                y = np.mean(y, axis=1)
        elif isinstance(audio_input, bytes):
            buffer = io.BytesIO(audio_input)
            y, file_sr = sf.read(buffer)
            # If multi-channel, convert to mono
            if y.ndim > 1:
                y = np.mean(y, axis=1)
            # Resample if sample rate doesn't match
            if file_sr != sr:
                y = librosa.resample(y.astype(np.float32), orig_sr=file_sr, target_sr=sr)
        elif isinstance(audio_input, io.BytesIO):
            audio_input.seek(0)
            y, file_sr = sf.read(audio_input)
            if y.ndim > 1:
                y = np.mean(y, axis=1)
            if file_sr != sr:
                y = librosa.resample(y.astype(np.float32), orig_sr=file_sr, target_sr=sr)
        elif isinstance(audio_input, str):
            y, _ = librosa.load(audio_input, sr=sr, mono=True, duration=duration)
        else:
            raise TypeError("Unsupported audio input format. Expected file path or bytes.")
    except Exception as e:
        raise ValueError(f"Failed to decode audio: {str(e)}")

    if y is None or len(y) == 0:
        raise ValueError("Decoded audio signal is empty.")

    # Limit to maximum duration
    max_len = int(sr * duration)
    if len(y) > max_len:
        y = y[:max_len]

    return y.astype(np.float32), sr


def reduce_audio_noise(y: np.ndarray, sr: int = 22050, noise_thresh_ratio: float = 0.05) -> np.ndarray:
    """
    Apply a simple spectral-gating noise reduction filter.
    Smooths stationary low-amplitude background hiss while keeping weather signals (rain, wind, thunder).
    """
    if y is None or len(y) == 0:
        raise ValueError("Cannot reduce noise on empty audio.")

    # Compute short-time Fourier transform
    stft = librosa.stft(y)
    magnitude, phase = librosa.magphase(stft)

    # Estimate background noise floor using bottom 10th percentile
    noise_est = np.percentile(magnitude, 10, axis=1, keepdims=True)
    noise_floor = noise_est * (1.0 + noise_thresh_ratio)

    # Soft spectral gating
    gain = np.maximum(0.0, 1.0 - (noise_floor / (magnitude + 1e-8)))
    filtered_mag = magnitude * gain

    # Inverse STFT
    cleaned = librosa.istft(filtered_mag * phase, length=len(y))
    return cleaned.astype(np.float32)


def normalize_audio(y: np.ndarray, target_peak: float = 0.95) -> np.ndarray:
    """
    Normalize audio waveform amplitude to avoid clipping and ensure consistent feature extraction.
    """
    if y is None or len(y) == 0:
        raise ValueError("Cannot normalize empty audio array.")

    max_val = np.max(np.abs(y))
    if max_val > 1e-6:
        return y * (target_peak / max_val)
    return y
