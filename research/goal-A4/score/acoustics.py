"""Frozen, dimensionless A4 effects on native mono 48 kHz speech."""
import math
import re

import numpy as np
from scipy.io import wavfile


def audio(path):
    hz, samples = wavfile.read(path)
    if hz != 48000 or samples.ndim != 1 or not len(samples):
        raise ValueError("expected mono 48 kHz speech")
    if samples.dtype.kind == "i":
        samples = samples.astype(np.float64) / (1 << (samples.dtype.itemsize * 8 - 1))
    elif samples.dtype.kind != "f":
        raise ValueError("unsupported WAV encoding")
    if not np.isfinite(samples).all():
        raise ValueError("nonfinite waveform")
    return samples.astype(np.float64)


def features(samples):
    """Log active seconds and a whisper proxy (1 minus periodicity in active frames)."""
    blocks = samples[:len(samples) // 960 * 960].reshape(-1, 960)
    power = np.mean(blocks**2, axis=1)
    if not (power > 0).any():
        raise ValueError("no speech energy")
    active = blocks[power >= np.quantile(power[power > 0], 0.90) * 0.001]
    if len(active) < 10:
        raise ValueError("below the pacing instrument's minimum 0.2 s active speech")
    # Search 90–400 Hz. Normalize each lag by the energy of its overlapping samples.
    frames = active - active.mean(axis=1, keepdims=True)
    lags = np.arange(120, 534)
    fft = np.fft.rfft(frames, n=2048, axis=1)
    ac = np.fft.irfft(fft * fft.conj(), n=2048, axis=1)[:, lags]
    cumulative = np.pad(np.cumsum(frames**2, axis=1), ((0, 0), (1, 0)))
    norm = np.sqrt(cumulative[:, 960 - lags] * (cumulative[:, -1:] - cumulative[:, lags]))
    periodicity = np.divide(ac, norm, out=np.zeros_like(ac), where=norm > 0).max(axis=1)
    return {"pace": math.log(len(active) * 0.02), "whisper": 1 - float(np.median(periodicity))}


def words(text):
    return re.findall(r"[a-z0-9]+", text.lower().replace("9", "nine"))


def wer(expected, observed):
    ref, hyp = words(expected), words(observed)
    if not ref:
        raise ValueError("empty reference transcription")
    old = list(range(len(hyp) + 1))
    for i, a in enumerate(ref, 1):
        new = [i]
        for j, b in enumerate(hyp, 1):
            new.append(min(old[j] + 1, new[-1] + 1, old[j-1] + (a != b)))
        old = new
    return old[-1] / len(ref)
