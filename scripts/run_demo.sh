#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

demo_python=${HELPMEDRESS_PYTHON:-"$HOME/.venvs/HelpMeDress/bin/python"}
export HELPMEDRESS_CLIP_CHECKPOINT=data/processed/checkpoints/clip_triplet_5000.pt
api_port=8001
export HELPMEDRESS_API_URL="http://127.0.0.1:$api_port"

if [[ ! -x "$demo_python" ]]; then
    echo "Python environment missing. Set up ~/.venvs/HelpMeDress or set HELPMEDRESS_PYTHON." >&2
    exit 1
fi

if [[ ! -r "$HELPMEDRESS_CLIP_CHECKPOINT" ]]; then
    echo "Demo checkpoint missing at $HELPMEDRESS_CLIP_CHECKPOINT." >&2
    exit 1
fi

if curl -s --max-time 2 "$HELPMEDRESS_API_URL/health" >/dev/null; then
    echo "Port $api_port is already serving HTTP. Use your running demo or stop it before relaunching." >&2
    exit 1
fi

if ! docker compose up -d qdrant; then
    echo "Could not start Qdrant. Check that Docker is running and try again." >&2
    exit 1
fi

"$demo_python" -m uvicorn src.api:app --host 127.0.0.1 --port "$api_port" &
api_pid=$!
frontend_pid=

cleanup() {
    kill "$api_pid" 2>/dev/null || true
    if [[ -n "$frontend_pid" ]]; then
        kill "$frontend_pid" 2>/dev/null || true
        wait "$frontend_pid" 2>/dev/null || true
    fi
    wait "$api_pid" 2>/dev/null || true
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

for attempt in {1..60}; do
    if ! kill -0 "$api_pid" 2>/dev/null; then
        echo "The demo API stopped during startup. See the output above." >&2
        exit 1
    fi
    if curl -fsS --max-time 1 "$HELPMEDRESS_API_URL/health" >/dev/null 2>&1; then
        break
    fi
    if [[ "$attempt" == 60 ]]; then
        echo "The demo API did not respond during startup. See the output above." >&2
        exit 1
    fi
    sleep 1
done

if ! curl -fsS --max-time 5 "$HELPMEDRESS_API_URL/items/count" | "$demo_python" -c '
import json
import sys

data = sys.stdin.read()
if not data:
    sys.exit(1)
count = json.loads(data)["count"]
if count <= 0:
    sys.exit(1)
print(f"Indexed items: {count}")
'; then
    echo "Could not read a populated demo catalog. See the catalog ingestion steps in README.md." >&2
    exit 1
fi

"$demo_python" -m streamlit run frontend/app.py \
    --server.address 127.0.0.1 --server.port 8503 --server.headless true \
    --browser.gatherUsageStats false &
frontend_pid=$!
wait "$frontend_pid"
