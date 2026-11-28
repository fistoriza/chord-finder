"""Key, chord and tempo detection for audio samples.

How it works (short version):
1. Strip drums/percussion with harmonic-percussive separation so they don't confuse the pitch analysis.
2. Turn the audio into a "chroma" picture: for every moment, how loud each of the 12 notes (C, C#, ... B) is.
3. Key: compare the overall note balance against known major/minor key profiles (Krumhansl-Kessler).
4. Chords: find the beats and bars, then pick ONE chord per bar (split in half only when the halves are
   clearly different). The bass note breaks ties, since in most beats the bass plays the root.
5. Bass line: the strongest low note on every beat.
"""

import numpy as np
import librosa

NOTES = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]

# Krumhansl-Kessler key profiles
MAJOR_PROFILE = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
MINOR_PROFILE = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])

# chord quality -> (intervals from root, suffix, weight). Weight < 1 nudges toward simpler chords.
CHORD_TYPES = {
    "maj":  ([0, 4, 7], "", 1.0),
    "min":  ([0, 3, 7], "m", 1.0),
    "7":    ([0, 4, 7, 10], "7", 0.96),
    "maj7": ([0, 4, 7, 11], "maj7", 0.96),
    "m7":   ([0, 3, 7, 10], "m7", 0.96),
    "dim":  ([0, 3, 6], "dim", 0.88),
    "sus2": ([0, 2, 7], "sus2", 0.86),
    "sus4": ([0, 5, 7], "sus4", 0.86),
}

SEVENTHS = {"7", "maj7", "m7"}

MAJOR_SCALE = [0, 2, 4, 5, 7, 9, 11]
MINOR_SCALE = [0, 2, 3, 5, 7, 8, 10]
MAJOR_DIATONIC = ["maj", "min", "min", "maj", "maj", "min", "dim"]
MINOR_DIATONIC = ["min", "dim", "maj", "min", "min", "maj", "maj"]
MAJOR_ROMAN = ["I", "ii", "iii", "IV", "V", "vi", "vii°"]
MINOR_ROMAN = ["i", "ii°", "III", "iv", "v", "VI", "VII"]


def _build_templates():
    names, labels, mats, weights = [], [], [], []
    for root in range(12):
        for q, (ivs, suffix, w) in CHORD_TYPES.items():
            if q not in ("maj", "min"):
                continue  # 7ths are added afterwards (_add_seventh); sus/dim are folded into maj/min
            t = np.zeros(12)
            for i in ivs:
                t[(root + i) % 12] = 1.0
            t[root] += 0.5  # roots tend to be emphasized
            names.append((root, q))
            labels.append(NOTES[root] + suffix)
            mats.append(t / np.linalg.norm(t))
            weights.append(w)
    return names, labels, np.array(mats), np.array(weights)


TEMPLATE_NAMES, TEMPLATE_LABELS, TEMPLATES, TEMPLATE_WEIGHTS = _build_templates()


def _add_seventh(root, quality, chroma_vec):
    """Upgrade a triad to a 7th chord when the 7th is clearly sounding."""
    if quality not in ("maj", "min"):
        return quality
    e = chroma_vec / (chroma_vec.max() + 1e-9)
    third = e[(root + (4 if quality == "maj" else 3)) % 12]
    fifth = e[(root + 7) % 12]
    ref = (third + fifth) / 2
    b7, M7 = e[(root + 10) % 12], e[(root + 11) % 12]
    if quality == "maj":
        if M7 >= 0.8 * ref and M7 > b7 * 1.5:  # strict: overtones of the 3rd/5th land on the maj7
            return "maj7"
        if b7 >= 0.8 * ref and b7 > M7 * 1.3:
            return "7"
    elif b7 >= 0.8 * ref and b7 > M7 * 1.3:
        return "m7"
    return quality


def chord_notes(root, quality):
    return [NOTES[(root + i) % 12] for i in CHORD_TYPES[quality][0]]


def detect_key(chroma, chords=None):
    """chords: optional list of (root, quality, duration) used to cross-check the key."""
    profile = chroma.sum(axis=1)
    if profile.sum() <= 0:
        return None
    results = []
    for tonic in range(12):
        for mode, ref in (("major", MAJOR_PROFILE), ("minor", MINOR_PROFILE)):
            r = np.corrcoef(profile, np.roll(ref, tonic))[0, 1]
            results.append((r, tonic, mode))
    if chords:
        total = sum(d for _, _, d in chords) or 1.0
        first, last = chords[0], chords[-1]
        rescored = []
        for r, tonic, mode in results:
            scale = {(tonic + i) % 12 for i in (MAJOR_SCALE if mode == "major" else MINOR_SCALE)}
            fit = sum(d for root, q, d in chords
                      if {(root + i) % 12 for i in CHORD_TYPES[q][0]} <= scale) / total
            want = ("maj", "maj7") if mode == "major" else ("min", "m7")
            home = sum(0.06 for root, q, _ in (first, last) if root == tonic and q in want)
            rescored.append((r * 0.6 + fit * 0.4 + home, tonic, mode))
        results = rescored
    results.sort(reverse=True)
    best_r, tonic, mode = results[0]
    second_r = results[1][0]
    # confidence: how clearly the winner beats the runner-up, mapped to 0-100
    margin = best_r - second_r
    confidence = float(np.clip(best_r, 0, 1) * 70 + np.clip(margin / 0.15, 0, 1) * 30)

    def describe(r, t, m):
        return {"tonic": NOTES[t], "mode": m, "name": f"{NOTES[t]} {m}", "score": round(float(r), 3)}

    rel = (tonic + 9) % 12 if mode == "major" else (tonic + 3) % 12
    rel_mode = "minor" if mode == "major" else "major"
    return {
        **describe(best_r, tonic, mode),
        "tonic_index": tonic,
        "confidence": round(confidence),
        "relative": f"{NOTES[rel]} {rel_mode}",
        "alternatives": [describe(*x) for x in results[1:4]],
        "scale": [NOTES[(tonic + i) % 12] for i in (MAJOR_SCALE if mode == "major" else MINOR_SCALE)],
        "diatonic_chords": diatonic_chords(tonic, mode),
        "note_profile": {NOTES[i]: round(float(v), 3) for i, v in enumerate(profile / profile.max())},
    }


def diatonic_chords(tonic, mode):
    scale = MAJOR_SCALE if mode == "major" else MINOR_SCALE
    quals = MAJOR_DIATONIC if mode == "major" else MINOR_DIATONIC
    romans = MAJOR_ROMAN if mode == "major" else MINOR_ROMAN
    out = []
    for deg, (iv, q, rn) in enumerate(zip(scale, quals, romans)):
        root = (tonic + iv) % 12
        out.append({"roman": rn, "name": NOTES[root] + CHORD_TYPES[q][1], "root": NOTES[root],
                    "quality": q, "notes": chord_notes(root, q)})
    return out


def roman_for(root, quality, key):
    if not key:
        return ""
    tonic = key["tonic_index"]
    scale = MAJOR_SCALE if key["mode"] == "major" else MINOR_SCALE
    romans_base = ["I", "II", "III", "IV", "V", "VI", "VII"]
    iv = (root - tonic) % 12
    if iv in scale:
        rn = romans_base[scale.index(iv)]
        prefix = ""
    else:
        # chromatic chord: express as flat of the degree above
        up = (iv + 1) % 12
        if up in scale:
            rn, prefix = romans_base[scale.index(up)], "b"
        else:
            rn, prefix = romans_base[scale.index((iv - 1) % 12)], "#"
    minorish = quality in ("min", "m7", "dim")
    rn = rn.lower() if minorish else rn
    suffix = {"dim": "°", "7": "7", "maj7": "maj7", "m7": "7", "sus2": "sus2", "sus4": "sus4"}.get(quality, "")
    return prefix + rn + suffix


BASS_BONUS = 0.08      # how much a matching bass note favours a chord root
SPLIT_MARGIN = 0.06    # how much better two half-bar chords must fit before a bar is split


def _beat_grid(beats, n_frames, has_beat, sr, hop, low_onset):
    """A regular grid of beat frames covering the whole clip (extends the detected beats to both ends)."""
    if not has_beat:
        step = int(round(0.5 * sr / hop))  # no clear beat: pretend 120 BPM -> 2 s "bars"
        return np.arange(0, n_frames, step)
    period = float(np.median(np.diff(beats)))
    beats = np.asarray(beats, dtype=float)

    # Beat trackers sometimes lock onto the off-beat (hi-hats). Kicks and bass notes land on the beat,
    # so if the low-end hits line up better half a beat away, shift the grid.
    def low_hits(frames):
        f = np.round(frames).astype(int)
        f = f[(f >= 0) & (f < len(low_onset))]
        return np.mean([low_onset[max(0, i - 1):i + 2].max() for i in f]) if len(f) else 0
    half = period / 2
    on, early, late = low_hits(beats), low_hits(beats - half), low_hits(beats + half)
    if max(early, late) > on * 1.25:
        beats = beats - half if early >= late else beats + half

    grid = [float(b) for b in beats]
    while grid[0] - period > -0.3 * period:
        grid.insert(0, grid[0] - period)
    while grid[-1] + period < n_frames - 0.5 * period:
        grid.append(grid[-1] + period)
    while len(grid) > 1 and grid[-1] > n_frames - 0.5 * period:
        grid.pop()  # a beat right at the very end is just a scrap
    grid = np.round(np.clip(grid, 0, n_frames - 1)).astype(int)
    if grid[0] < 0.3 * period:
        grid[0] = 0  # the clip starts on a beat
    return np.unique(grid)


def _bar_phase(beat_chroma, beat_bass, from_selection):
    """Which beat (0-3) is the downbeat. A selection's start is always bar 1.

    Chords and bass notes change on bar lines, so pick the beat position where the harmony (2 beats
    before vs 2 beats after) changes the most. Every beat counts equally, however loud it is.
    Small preference for the clip starting on bar 1, since most loops do.
    """
    n = beat_chroma.shape[1]
    if from_selection or n < 8:
        return 0
    unit = lambda m: m / (np.linalg.norm(m, axis=0, keepdims=True) + 1e-9)
    feat = np.vstack([unit(beat_chroma), unit(beat_bass)])  # both per-beat normalised
    change = np.zeros(n)
    for i in range(2, n - 1):
        a, b = feat[:, i - 2:i].sum(axis=1), feat[:, i:i + 2].sum(axis=1)
        change[i] = 1 - a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9)
    scores = [change[[i for i in range(p, n, 4) if i >= 2]].mean() for p in range(4)]
    scores[0] *= 1.1
    return int(np.argmax(scores))


def analyze(path, start=None, end=None, sr=22050):
    offset = float(start) if start else 0.0
    duration = (float(end) - offset) if end else None
    y, sr = librosa.load(path, sr=sr, mono=True, offset=offset, duration=duration)
    total = len(y) / sr
    if total < 0.25:
        raise ValueError("Slice is too short — select at least a quarter of a second.")

    y_harm, _ = librosa.effects.hpss(y, margin=2.0)
    hop = 512

    tempo, beats = librosa.beat.beat_track(y=y, sr=sr, hop_length=hop, units="frames")
    tempo = float(np.atleast_1d(tempo)[0])
    has_beat = len(beats) >= 4 and 50 < tempo < 220

    chroma = librosa.feature.chroma_cqt(y=y_harm, sr=sr, hop_length=hop, bins_per_octave=36)
    n_frames = chroma.shape[1]
    bass_cqt = np.abs(librosa.cqt(y_harm, sr=sr, hop_length=hop, fmin=librosa.note_to_hz("C1"),
                                  n_bins=36, bins_per_octave=12))  # C1–B3
    bass_chroma = bass_cqt.reshape(3, 12, -1).sum(axis=0)[:, :n_frames]
    rms = librosa.feature.rms(y=y_harm, hop_length=hop)[0][:n_frames]
    low_onset = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop, fmax=200)[:n_frames]

    key = detect_key(chroma * rms)

    # ---- per-beat features ----
    grid = _beat_grid(beats, n_frames, has_beat, sr, hop, low_onset)
    bounds = librosa.util.fix_frames(grid, x_min=0, x_max=n_frames)
    beat_chroma = librosa.util.sync(chroma * rms, bounds, aggregate=np.sum)      # energy-weighted
    beat_bass = librosa.util.sync(bass_chroma, bounds, aggregate=np.sum)
    beat_rms = librosa.util.sync(rms[None, :], bounds, aggregate=np.mean)[0]
    beat_onset = librosa.util.sync(low_onset[None, :], bounds, aggregate=np.max)[0]
    beat_t = librosa.frames_to_time(bounds, sr=sr, hop_length=hop)
    beat_t[-1] = total
    n_beats = beat_chroma.shape[1]

    # ---- bars ----
    phase = _bar_phase(beat_chroma, beat_bass, from_selection=start is not None)
    bar_starts = list(range(phase, n_beats, 4))
    if bar_starts and n_beats - bar_starts[-1] < 2 and len(bar_starts) > 1:
        bar_starts.pop()  # a trailing scrap shorter than 2 beats joins the last bar
    segments = ([(0, bar_starts[0])] if bar_starts and bar_starts[0] > 0 else [])  # pickup
    segments += [(a, b) for a, b in zip(bar_starts, bar_starts[1:] + [n_beats])]
    if not segments:
        segments = [(0, n_beats)]

    key_scale = set(key["scale"]) if key else set()
    key_boost = np.array([1.04 if set(chord_notes(r, q)) <= key_scale else 1.0 for r, q in TEMPLATE_NAMES])
    template_roots = np.array([r for r, _ in TEMPLATE_NAMES])
    loud = beat_rms.max() + 1e-9

    def fit(a, b):
        """(scores per template, chroma vector, bass vector) for beats a..b."""
        vec = beat_chroma[:, a:b].sum(axis=1)
        bass = beat_bass[:, a:b].sum(axis=1)
        v = vec / (np.linalg.norm(vec) + 1e-9)
        sc = (TEMPLATES @ v) * TEMPLATE_WEIGHTS * key_boost
        sc = sc + BASS_BONUS * (bass / (bass.max() + 1e-9))[template_roots]
        return sc, v, bass

    def silent(a, b):
        return beat_rms[a:b].mean() < 0.04 * loud

    # one chord per bar; split a bar in half only if the halves clearly want different chords
    pieces = []
    for a, b in segments:
        whole, v, bass = fit(a, b)
        if b - a >= 4:
            m = a + (b - a) // 2
            s1, v1, b1 = fit(a, m)
            s2, v2, b2 = fit(m, b)
            i1, i2, iw = int(np.argmax(s1)), int(np.argmax(s2)), int(np.argmax(whole))

            def steady(lo, hi, idx):  # every beat of this half agrees on the chord (no passing chords)
                return all(fit(k, k + 1)[0][idx] >= fit(k, k + 1)[0].max() - 0.03 for k in range(lo, hi))

            changed = [(s_, ix, lo, hi) for s_, ix, lo, hi in ((s1, i1, a, m), (s2, i2, m, b)) if ix != iw]
            real = all(s_[ix] - s_[iw] > SPLIT_MARGIN and steady(lo, hi, ix) for s_, ix, lo, hi in changed)
            if i1 != i2 and changed and real and not silent(a, m) and not silent(m, b):
                pieces += [(a, m, s1, v1, b1), (m, b, s2, v2, b2)]
                continue
        pieces.append((a, b, whole, v, bass))

    chords = []
    for a, b, sc, v, bass in pieces:
        if silent(a, b):
            chords.append({"a": a, "b": b, "root": None})
            continue
        idx = int(np.argmax(sc))
        root, q = TEMPLATE_NAMES[idx]
        chords.append({"a": a, "b": b, "root": root, "quality": q, "score": float(sc[idx]),
                       "v": v, "bass": int(np.argmax(bass))})

    # merge neighbours that ended up with the same chord
    merged = []
    for c in chords:
        p = merged[-1] if merged else None
        if p and p["root"] == c["root"] and p.get("quality") == c.get("quality"):
            p["b"] = c["b"]
            if c["root"] is not None:
                p["v"] = p["v"] + c["v"]
                p["_scores"].append(c["score"])
        else:
            merged.append({**c, "_scores": [c.get("score", 0)]})

    for m in merged:
        if m["root"] is not None:
            m["quality"] = _add_seventh(m["root"], m["quality"], m["v"])
            # main bass = the note on the 1 (where the root usually lands), unless that beat has no bass
            first = beat_bass[:, m["a"]]
            span = beat_bass[:, m["a"]:m["b"]].sum(axis=1)
            m["bass"] = int(np.argmax(first if first.sum() > 0.12 * beat_bass.sum(axis=0).max() else span))

    voiced = [(m["root"], m["quality"], beat_t[m["b"]] - beat_t[m["a"]]) for m in merged if m["root"] is not None]
    if voiced:
        key = detect_key(chroma * rms, voiced)

    def bar_no(beat):
        return (beat - phase) // 4 + 1  # pickup beats -> bar 0

    out_chords = []
    for m in merged:
        entry = {"start": round(float(beat_t[m["a"]]) + offset, 3), "end": round(float(beat_t[m["b"]]) + offset, 3),
                 "bar": int(bar_no(m["a"])), "bars": round((m["b"] - m["a"]) / 4, 2), "label": "N.C."}
        if m["root"] is not None:
            entry.update({
                "label": NOTES[m["root"]] + CHORD_TYPES[m["quality"]][1],
                "root": NOTES[m["root"]],
                "quality": m["quality"],
                "notes": chord_notes(m["root"], m["quality"]),
                "bass": NOTES[m["bass"]],
                "roman": roman_for(m["root"], m["quality"], key),
                "confidence": round(float(np.clip((np.mean(m["_scores"]) - 0.65) / 0.35, 0, 1) * 100)),
            })
        out_chords.append(entry)

    # ---- bass line: strongest low note on each beat ----
    bass_energy = beat_bass.sum(axis=0)
    bass_line = []
    for i in range(n_beats):
        quiet = bass_energy[i] < 0.12 * (bass_energy.max() + 1e-9) or beat_rms[i] < 0.04 * loud
        bass_line.append({"start": round(float(beat_t[i]) + offset, 3), "end": round(float(beat_t[i + 1]) + offset, 3),
                          "note": None if quiet else NOTES[int(np.argmax(beat_bass[:, i]))],
                          "downbeat": bool(i >= phase and (i - phase) % 4 == 0)})

    progression = []
    for c in out_chords:
        if c["label"] != "N.C." and (not progression or progression[-1] != c["label"]):
            progression.append(c["label"])

    if key:
        key = {k: v for k, v in key.items() if k != "tonic_index"}

    return {
        "duration": round(total, 3),
        "offset": round(offset, 3),
        "tempo": round(tempo, 1) if has_beat else 0,
        "key": key,
        "bars": [round(float(beat_t[i]) + offset, 3) for i in bar_starts],
        "chords": out_chords,
        "bass_line": bass_line,
        "progression": progression,
    }
