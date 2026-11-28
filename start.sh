#!/bin/zsh
# Start Chord Finder and open it in your browser.
cd "$(dirname "$0")"
(sleep 2 && open "http://127.0.0.1:5055") &
exec .venv/bin/python app.py
