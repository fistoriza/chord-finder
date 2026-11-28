# Chord Finder

Drop an audio sample → get its **key**, the **main chord in each bar**, the **bass note on every beat**, the **tempo**, and the other chords that fit the key.

Chords are picked one per bar (assuming 4/4); a bar is only split in half when both halves are clearly different chords, so passing chords are ignored. If the bar lines look a beat off, select the loop starting on the "1" and analyze the selection — the selection's start becomes bar 1.

## Setup (first time only)

You need **Python 3.10 or newer**. These steps are for macOS; see the note below for Windows/Linux.

1. **Install the audio tools** with [Homebrew](https://brew.sh):
   ```bash
   brew install python ffmpeg rubberband
   ```
   - `ffmpeg` lets the app open M4A/AAC files (WAV, MP3, AIFF and FLAC work without it).
   - `rubberband` gives high-quality *Keep tempo* pitch shifting. Optional: without it the app falls back
     to a built-in method that sounds a little smeary.

2. **Download the app** and go into its folder:
   ```bash
   git clone https://github.com/fistoriza/chord-finder.git
   cd chord-finder
   ```
   (Or click **Code → Download ZIP** on GitHub and unzip it.)

3. **Install the Python packages** into a private environment inside the folder (takes a minute or two):
   ```bash
   python3 -m venv .venv
   .venv/bin/pip install -r requirements.txt
   ```

**Windows / Linux:** install Python, ffmpeg and (optionally) Rubber Band with your usual package manager,
do steps 2–3 (on Windows use `.venv\Scripts\pip` instead of `.venv/bin/pip`), then start the app with
`.venv/bin/python app.py` (Windows: `.venv\Scripts\python app.py`) and open http://127.0.0.1:5055.

## Start it
Double-click **`Chord Finder.command`** (or run `./start.sh`). It opens http://127.0.0.1:5055 in your browser.
Stop it by closing that Terminal window (or Ctrl+C).

If macOS says the file can't be opened (common for downloaded ZIPs), right-click it → **Open** → **Open**,
or run `chmod +x "Chord Finder.command" start.sh` in the folder once.

## Use it
- Drop a WAV / MP3 / AIFF / FLAC / M4A anywhere on the page.
- Drag across the waveform to select a slice → **Analyze selection**.
- Click any chord (or bass note) to hear it; double-click a chord on the timeline to play the sample from there.
- **Loop** (or press `L`): loops the selection, or the whole sample if nothing is selected.
  Drag a new selection while it plays to move the loop.
- **Pitch**: −/+ shifts the sample in semitones; key and chord names follow along.
  - *Keep tempo* — pitch only (Rubber Band, high quality; takes a second to prepare).
  - *Repitch* — pitch and speed together, like a sampler/turntable (BPM updates).
  - **Download WAV** saves the shifted sample (24-bit) for your DAW.
- **Zoom**: −/+/Fit buttons, pinch or ⌘+scroll on the waveform, or the `+` `-` `0` keys.
  Scroll sideways or drag the bar under the chords to move around.

## Files
- `analyzer.py` — the detection engine (librosa)
- `shifter.py` — pitch shifting (Rubber Band / resampling)
- `app.py` — local web server (Flask), only reachable from your own computer
- `static/index.html` — the interface
- `make_test_samples.py` / `test_samples/` — synthetic loops with known chords, for checking accuracy
