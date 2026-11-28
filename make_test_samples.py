"""Generate synthetic test loops with known chords (to check the analyzer).

Each bar is 4 beats; each beat is (chord notes, bass note) in MIDI (C4 = 60).
"""
import os

import librosa
import numpy as np
import soundfile as sf

sr = 22050
rng = np.random.default_rng(0)


def tone(midi, dur, decay=1.2):
    t = np.arange(int(sr * dur)) / sr
    f = librosa.midi_to_hz(midi)
    env = np.minimum(1, t * 30) * np.exp(-t * decay)
    return env * sum(np.sin(2 * np.pi * f * k * t) / k ** 1.3 for k in range(1, 6))


def kick(dur):
    t = np.arange(int(sr * dur)) / sr
    return np.sin(2 * np.pi * (50 + 120 * np.exp(-t * 30)) * t) * np.exp(-t * 12)


def add(y, x, at):
    i = int(at * sr)
    n = min(len(x), len(y) - i)
    if n > 0:
        y[i:i + n] += x[:n]


def render(beats, bpm, name, drums=True, melody=None):
    """beats: list of (chord_notes, bass_note) per beat. Chords re-strike when they change."""
    b = 60 / bpm
    y = np.zeros(int(sr * b * len(beats)) + sr)
    prev = None
    for i, (chord, bass) in enumerate(beats):
        if chord != prev:  # sustain the chord until it changes
            n = 1
            while i + n < len(beats) and beats[i + n][0] == chord:
                n += 1
            for m in chord:
                add(y, 0.8 * tone(m, b * n, decay=0.5), i * b)
            prev = chord
        add(y, 1.2 * tone(bass, b * 0.95, decay=2.5), i * b)
        if drums:
            add(y, 1.5 * kick(b), i * b)
            hat = rng.standard_normal(int(0.03 * sr)) * 0.3 * np.exp(-np.arange(int(0.03 * sr)) / 80)
            add(y, hat, (i + 0.5) * b)
    if melody:  # non-chord tones on top, one per beat
        for i, m in enumerate(melody):
            if m:
                add(y, 0.5 * tone(m, b * 0.9, decay=3), i * b)
    y = y[: int(sr * b * len(beats))]
    y /= np.abs(y).max() * 1.1
    sf.write(os.path.join("test_samples", name), y, sr)


def bar(chord, bass):  # 4 beats of one chord, bass on the root
    return [(chord, bass)] * 4


C, Am, F, G, Em, D, E = [48, 60, 64, 67], [57, 60, 64], [57, 60, 65], [55, 59, 62], [55, 59, 64], [57, 62, 66], [56, 59, 64]
Dm7, G7, Cmaj7 = [62, 65, 69, 72], [62, 65, 67, 71], [60, 64, 67, 71]

if __name__ == "__main__":
    os.makedirs("test_samples", exist_ok=True)
    # simple loops, one chord per bar
    render(bar(C, 36) + bar(Am, 45) + bar(F, 41) + bar(G, 43), 90, "C_Am_F_G_90bpm.wav")
    render(bar(Am, 45) + bar(F, 41) + bar(C, 36) + bar(G, 43), 85, "Am_F_C_G_85bpm.wav")
    render(bar(Dm7, 38) + bar(G7, 43) + bar(Cmaj7, 36) * 2, 80, "Dm7_G7_Cmaj7_80bpm.wav", drums=False)
    render((bar(Em, 40) + bar(C, 36) + bar(G, 43) + bar(D, 38)) * 2, 140, "Em_C_G_D_140bpm.wav")

    # walking bass + one-beat passing chords + melody: should still read Am | F | C | G
    walk = [(Am, 45), (Am, 48), (Am, 52), (Am, 43),
            (F, 41), (F, 45), (F, 48), (E, 40),      # passing E on beat 4
            (C, 36), (C, 40), (C, 43), (C, 47),
            (G, 43), (G, 47), (G, 50), (Em, 40)]     # passing Em on beat 4
    mel = [76, 74, 72, None, 77, 76, 74, None, 79, 77, 76, 74, 74, 72, 71, None]
    render(walk * 2, 92, "walking_Am_F_C_G_92bpm.wav", melody=mel * 2)

    # two chords in the last bar: C | Am | F G  (the F G should split)
    render(bar(C, 36) + bar(Am, 45) + [(F, 41)] * 2 + [(G, 43)] * 2, 96, "C_Am_FG_96bpm.wav")

    # one-beat pickup of G before bar 1: G | C | F | G | C
    render([(G, 43)] + bar(C, 36) + bar(F, 41) + bar(G, 43) + bar(C, 36), 100, "pickup_C_F_G_C_100bpm.wav")
