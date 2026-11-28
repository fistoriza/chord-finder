"""Pitch shifting for samples.

Two modes, like a sampler:
- "keep"    : change pitch, keep tempo (Rubber Band R3 engine; falls back to librosa if missing)
- "repitch" : tape / MPC style — pitch and speed change together (simple resample)
"""

import os
import shutil
import subprocess
import tempfile

import librosa
import numpy as np
import soundfile as sf


def shift(in_path, semitones, mode="keep"):
    """Return the path of a new 24-bit WAV, shifted by `semitones`."""
    semitones = float(semitones)
    y, sr = librosa.load(in_path, sr=None, mono=False)  # keep stereo + original sample rate
    y = np.atleast_2d(y)  # (channels, samples)
    out = tempfile.NamedTemporaryFile(suffix=".wav", delete=False).name

    if mode == "repitch":
        rate = 2 ** (semitones / 12)
        # pretend the audio was recorded at sr*rate, then resample to sr -> faster + higher
        y2 = librosa.resample(y, orig_sr=sr * rate, target_sr=sr, res_type="soxr_vhq")
        sf.write(out, y2.T, sr, subtype="PCM_24")
        return out

    if shutil.which("rubberband"):
        src = tempfile.NamedTemporaryFile(suffix=".wav", delete=False).name
        try:
            sf.write(src, y.T, sr, subtype="FLOAT")
            subprocess.run(["rubberband", "-3", "-p", str(semitones), src, out],
                           check=True, capture_output=True)
            # rewrite as 24-bit so DAWs open it everywhere
            z, zsr = sf.read(out, always_2d=True)
            sf.write(out, np.clip(z, -1, 1), zsr, subtype="PCM_24")
        finally:
            os.unlink(src)
        return out

    y2 = librosa.effects.pitch_shift(y, sr=sr, n_steps=semitones)
    sf.write(out, y2.T, sr, subtype="PCM_24")
    return out
