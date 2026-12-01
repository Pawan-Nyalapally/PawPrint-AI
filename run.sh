#!/usr/bin/env bash
# PawPrint AI — local launcher
# Usage: ./run.sh [--open]

set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$DIR"

OPEN_BROWSER=0
case "${1:-}" in
    --open|-o) OPEN_BROWSER=1 ;;
    "") ;;
    *) echo "Usage: ./run.sh [--open]"; exit 2 ;;
esac

if [ -x "$DIR/venv/bin/python" ]; then
    PY="$DIR/venv/bin/python"
else
    PY="$(command -v python3 || command -v python)"
fi

MODEL="backend/model/footprint_cnn_final.keras"
CLASSES="backend/model/class_indices.json"

if [ ! -f "$MODEL" ]; then
    echo "ERROR: active model not found: $MODEL"
    echo "       Restore it from backend/model/archive/v1_65/ or retrain."
    exit 1
fi
if [ ! -f "$CLASSES" ]; then
    echo "ERROR: class mapping not found: $CLASSES"
    exit 1
fi

PORT="$("$PY" -c "import json; print(json.load(open('backend/app_config.json'))['flask']['port'])")"
CLASS_COUNT="$("$PY" -c "import json; print(len(json.load(open('$CLASSES'))))")"
MODEL_SIZE="$(du -h "$MODEL" | cut -f1 | tr -d ' ')"

echo "🐾 PawPrint AI"
echo "   python  : $PY"
echo "   model   : $MODEL ($MODEL_SIZE)"
echo "   classes : $CLASS_COUNT"
echo "   url     : http://127.0.0.1:$PORT"
echo "   stop    : Ctrl+C"
echo

if [ "$OPEN_BROWSER" = "1" ]; then
    ( sleep 5; open "http://127.0.0.1:$PORT" >/dev/null 2>&1 || true ) &
fi

exec env PYTHONPATH="$DIR" "$PY" backend/app.py
