"""Chord Finder — local web app. Run: ./start.sh  (then open http://127.0.0.1:5055)"""

import os
import tempfile
import warnings

from flask import Flask, after_this_request, jsonify, request, send_file, send_from_directory

import analyzer
import shifter

warnings.filterwarnings("ignore")

HERE = os.path.dirname(os.path.abspath(__file__))
app = Flask(__name__, static_folder=os.path.join(HERE, "static"))
app.config["MAX_CONTENT_LENGTH"] = 200 * 1024 * 1024  # 200 MB


@app.get("/")
def index():
    return send_from_directory(app.static_folder, "index.html")


@app.post("/analyze")
def analyze_route():
    f = request.files.get("file")
    if not f:
        return jsonify(error="No file uploaded"), 400
    ext = os.path.splitext(f.filename or "")[1].lower() or ".wav"
    start = request.form.get("start") or None
    end = request.form.get("end") or None
    with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp:
        f.save(tmp.name)
        path = tmp.name
    try:
        return jsonify(analyzer.analyze(path, start=start, end=end))
    except Exception as e:  # show a readable message in the UI
        return jsonify(error=str(e) or e.__class__.__name__), 422
    finally:
        os.unlink(path)


@app.post("/shift")
def shift_route():
    """Return a pitch-shifted WAV. Form fields: file, semitones, mode (keep|repitch)."""
    f = request.files.get("file")
    if not f:
        return jsonify(error="No file uploaded"), 400
    ext = os.path.splitext(f.filename or "")[1].lower() or ".wav"
    with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp:
        f.save(tmp.name)
        path = tmp.name
    try:
        out = shifter.shift(path, request.form.get("semitones", 0), request.form.get("mode", "keep"))
    except Exception as e:
        return jsonify(error=str(e) or e.__class__.__name__), 422
    finally:
        os.unlink(path)

    @after_this_request
    def _cleanup(resp):
        try:
            os.unlink(out)
        except OSError:
            pass
        return resp

    return send_file(out, mimetype="audio/wav")


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5055))
    print(f"\n  Chord Finder running at http://127.0.0.1:{port}\n")
    app.run(host="127.0.0.1", port=port, debug=False)
