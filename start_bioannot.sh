#!/usr/bin/env bash
# Start the BioAnnot launcher and open it in a browser.
#
# Intended to be double-clicked (or run from the BioAnnot.desktop entry) by
# someone who does not use a terminal, so it resolves its own paths, finds the
# conda environment itself, and reuses an already-running server rather than
# failing on a port clash.

set -euo pipefail

HOST=127.0.0.1
PORT="${BIOANNOT_PORT:-8765}"
URL="http://${HOST}:${PORT}"

REPO_ROOT="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"
cd "$REPO_ROOT"

open_browser() {
  # Give the browser a moment so it doesn't race the first request.
  ( sleep 1; xdg-open "$URL" >/dev/null 2>&1 || true ) &
}

# Already running? Just open a tab — a second server on the same port would die
# immediately and look like a crash.
if command -v curl >/dev/null 2>&1 && curl -fsS --max-time 2 "$URL/api/runs" >/dev/null 2>&1; then
  echo "BioAnnot is already running at $URL"
  open_browser
  exit 0
fi

# Locate an interpreter with the pipeline's dependencies installed.
PYTHON=""
for candidate in \
  "${BIOANNOT_PYTHON:-}" \
  "$HOME/miniforge3/envs/bio_annot/bin/python" \
  "$HOME/miniconda3/envs/bio_annot/bin/python" \
  "$HOME/anaconda3/envs/bio_annot/bin/python"
do
  if [ -n "$candidate" ] && [ -x "$candidate" ]; then PYTHON="$candidate"; break; fi
done

if [ -z "$PYTHON" ] && command -v conda >/dev/null 2>&1; then
  PYTHON="$(conda run -n bio_annot which python 2>/dev/null || true)"
fi

if [ -z "$PYTHON" ] || [ ! -x "$PYTHON" ]; then
  MESSAGE="Could not find the 'bio_annot' Python environment.
Create it with:  mamba create -n bio_annot python=3.11 -y
then:            mamba activate bio_annot && pip install -r requirements.txt"
  echo "$MESSAGE" >&2
  command -v zenity >/dev/null 2>&1 && zenity --error --width=460 --text="$MESSAGE"
  exit 1
fi

if ! "$PYTHON" -c "import fastapi, uvicorn" >/dev/null 2>&1; then
  echo "Installing the launcher's dependencies (one time)…"
  "$PYTHON" -m pip install --quiet "fastapi>=0.110" "uvicorn[standard]>=0.29"
fi

echo "Starting BioAnnot at $URL  (press Ctrl+C to stop)"
open_browser
exec "$PYTHON" -m uvicorn webapp.app:app --host "$HOST" --port "$PORT" --log-level warning
