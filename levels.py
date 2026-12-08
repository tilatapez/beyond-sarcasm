"""Loudness leveling used for every released clip (v0.1 and v0.2), so clip volume can't act as a
channel cue and quiet recordings are easy to hear. Labels are not affected.

Rule: scale to -20 dBFS RMS, then lower the gain if needed so the peak stays at or below -1 dBFS.
Usage (as a module): from levels import level_file; level_file(src, dst)
"""
import numpy as np, soundfile as sf

TARGET_DB, PEAK_DB = -20.0, -1.0

def level(x):
    rms = np.sqrt((x ** 2).mean())
    if rms < 1e-6:
        return x
    g = 10 ** (TARGET_DB / 20) / rms
    peak = np.abs(x).max() * g
    if peak > 10 ** (PEAK_DB / 20):
        g *= 10 ** (PEAK_DB / 20) / peak
    return (x * g).astype("float32")

def level_file(src, dst):
    x, sr = sf.read(src, dtype="float32")
    sf.write(dst, level(x), sr, subtype="PCM_16")
