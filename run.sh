#!/usr/bin/env bash
# Start everything with one command: the API in the background, then the web page.
#
#   ./run.sh
#
# The API key is read once from the .env file next to this script. Stopping the
# page (Ctrl+C) also stops the API. Ports can be overridden:
#
#   API_PORT=9000 UI_PORT=8600 ./run.sh
#
# After changing the code, restart cleanly (stops anything already running first):
#
#   ./run.sh --restart

set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_DIR"

API_PORT="${API_PORT:-8090}"
UI_PORT="${UI_PORT:-8501}"
API_URL="http://127.0.0.1:${API_PORT}"
VENV="${PROJECT_DIR}/.venv/bin"
API_LOG="${PROJECT_DIR}/data/api.log"

if [[ ! -x "${VENV}/uvicorn" || ! -x "${VENV}/streamlit" ]]; then
    echo "The virtualenv at ${PROJECT_DIR}/.venv is missing or incomplete."
    echo "Create it with:  python3.13 -m venv .venv && .venv/bin/pip install -e ."
    exit 1
fi

if [[ -f .env ]] && grep -qE '^OPENAI_BASE_URL=.+' .env; then
    echo "Using the local model from ${PROJECT_DIR}/.env (no API key needed)"
elif [[ -f .env ]] && grep -qE '^(ANTHROPIC_API_KEY|OPENAI_API_KEY)=.+' .env; then
    echo "Using the API key from ${PROJECT_DIR}/.env"
else
    echo "No API key found in ${PROJECT_DIR}/.env — the app will run, but answers will not be"
    echo "generated (you will get the retrieved evidence instead)."
    echo "To enable answers, add one line to that file:  ANTHROPIC_API_KEY=sk-ant-..."
fi

api_pid=""
ollama_pid=""
cleanup() {
    # Only stop what this script started; an Ollama you launched yourself keeps running.
    for pid in "${api_pid}" "${ollama_pid}"; do
        if [[ -n "${pid}" ]] && kill -0 "${pid}" 2>/dev/null; then
            kill "${pid}" 2>/dev/null || true
            wait "${pid}" 2>/dev/null || true
        fi
    done
}
trap cleanup EXIT INT TERM

restart=false
if [[ "${1:-}" == "--restart" ]]; then
    restart=true
fi

port_busy() { lsof -nP -iTCP:"$1" -sTCP:LISTEN >/dev/null 2>&1; }

if [[ "${restart}" == true ]]; then
    echo "Stopping anything already running…"
    pkill -f "streamlit run app/ui/streamlit_app.py" 2>/dev/null || true
    pkill -f "uvicorn app.main:app" 2>/dev/null || true
    for _ in $(seq 1 20); do
        port_busy "${API_PORT}" || port_busy "${UI_PORT}" || break
        sleep 0.5
    done
    # The run.sh being torn down stops the Ollama *it* started from its EXIT trap, and that
    # can land after the ports are free. Wait for those scripts to go, so the model-server
    # check below sees a settled system rather than one about to lose its server.
    for _ in $(seq 1 20); do
        pgrep -f "run\.sh" 2>/dev/null | grep -qvx "$$" || break
        sleep 0.5
    done
fi

if port_busy "${UI_PORT}"; then
    if curl -fsS -m 2 "${API_URL}/api/v1/health" >/dev/null 2>&1; then
        echo "A page is already open at http://localhost:${UI_PORT}."
        echo "Use it as it is, or restart with the current code:  ./run.sh --restart"
        exit 1
    fi
    if port_busy "${API_PORT}"; then
        # Something holds the API port but is not answering yet: it is still starting.
        # Killing it here would throw away a model load already in progress.
        echo "A page is open at http://localhost:${UI_PORT} and its API is still starting."
        echo "Give it a minute and reload the page, or restart both:  ./run.sh --restart"
        exit 1
    fi
    # The page is up but the API behind it is gone (crash, or stopped by hand): restart both.
    echo "The page is running but the API is not answering — restarting both."
    pkill -f "streamlit run app/ui/streamlit_app.py" 2>/dev/null || true
    pkill -f "uvicorn app.main:app" 2>/dev/null || true
    for _ in $(seq 1 20); do
        port_busy "${UI_PORT}" || break
        sleep 0.5
    done
fi


# Order matters: the kills above must happen before the model server is checked. A
# previous run.sh dies here, and its EXIT trap stops the Ollama *it* started - so a
# check made earlier would see a server that is about to disappear.
# A local model server (Ollama, LM Studio) writes the answers. Start it if it is not already up.
setting() { grep -E "^$1=" .env 2>/dev/null | tail -1 | cut -d= -f2- || true; }
model_server_up() {
    curl -fsS -m 3 "${local_url%/v1}/api/tags" >/dev/null 2>&1 || curl -fsS -m 3 "${local_url}/models" >/dev/null 2>&1
}

local_url="${OPENAI_BASE_URL:-$(setting OPENAI_BASE_URL)}"
local_model="${LLM_MODEL:-$(setting LLM_MODEL)}"

if [[ -n "${local_url}" ]]; then
    # Models can live anywhere (e.g. an external SSD); .env wins, then the inherited value.
    models_dir="$(setting OLLAMA_MODELS)"
    [[ -n "${models_dir}" ]] && export OLLAMA_MODELS="${models_dir}"

    if model_server_up; then
        echo "Local model server already running at ${local_url}"
    elif [[ -n "${models_dir}" && ! -d "${models_dir}" ]]; then
        # The models live somewhere that is not there right now - usually an unplugged
        # external drive. Say that in one line instead of letting Ollama fail with a
        # wall of log output whose cause is on the very last line.
        echo "WARNING: the model store ${models_dir} does not exist (OLLAMA_MODELS in .env)."
        if [[ "${models_dir}" == /Volumes/* ]]; then
            echo "  Plug in $(printf '%s' "${models_dir}" | cut -d/ -f1-3) and run ./run.sh again."
        else
            echo "  Create it, or point OLLAMA_MODELS at where the models actually live."
        fi
        echo "  The app will still run, but answers cannot be written until the model server is up."
    elif command -v ollama >/dev/null 2>&1; then
        mkdir -p "${PROJECT_DIR}/data"
        echo "Starting Ollama (log: ${PROJECT_DIR}/data/ollama.log)"
        ollama serve >>"${PROJECT_DIR}/data/ollama.log" 2>&1 &
        ollama_pid=$!
        for _ in $(seq 1 30); do
            model_server_up && break
            if ! kill -0 "${ollama_pid}" 2>/dev/null; then
                echo "Ollama failed to start. Last lines of data/ollama.log:"
                tail -n 10 "${PROJECT_DIR}/data/ollama.log"
                break
            fi
            sleep 1
        done
        model_server_up && echo "Ollama ready at ${local_url}"
    else
        echo "WARNING: no model server at ${local_url} and Ollama is not installed."
        echo "  Install it with:  brew install ollama"
        echo "  The app will still run, but answers cannot be written until it is up."
    fi

    if [[ -n "${local_model}" ]] && model_server_up; then
        if ! ollama list 2>/dev/null | awk '{print $1}' | grep -qx "${local_model}"; then
            echo "WARNING: the model '${local_model}' is not downloaded yet."
            echo "  Get it with:  ollama pull ${local_model}"
        fi
    fi
fi

if curl -fsS -m 2 "${API_URL}/api/v1/health" >/dev/null 2>&1; then
    echo "Reusing the API already running on port ${API_PORT} (started before any recent code changes;"
    echo "  use ./run.sh --restart to reload it)"
elif port_busy "${API_PORT}"; then
    # An API is already on the port but not answering health yet - it is still starting,
    # which on a first run means downloading embedding models and can take minutes.
    # Embedded Qdrant allows one client per storage directory, so starting a second API
    # here would crash on the storage lock. Wait for the one that is already going.
    echo "An API is already starting on port ${API_PORT} — waiting for it to be ready"
    echo "  (a first run downloads the embedding models; log: ${API_LOG})"
    for _ in $(seq 1 300); do
        curl -fsS -m 2 "${API_URL}/api/v1/health" >/dev/null 2>&1 && break
        port_busy "${API_PORT}" || break
        sleep 1
    done
    if ! curl -fsS -m 2 "${API_URL}/api/v1/health" >/dev/null 2>&1; then
        echo "That API never became ready. Last lines of ${API_LOG}:"
        tail -n 20 "${API_LOG}"
        echo "To stop it and start fresh:  ./run.sh --restart"
        exit 1
    fi
    echo "The API on port ${API_PORT} is ready"
else
    mkdir -p "${PROJECT_DIR}/data"
    echo "Starting the API on ${API_URL} (log: ${API_LOG})"
    "${VENV}/uvicorn" app.main:app --port "${API_PORT}" >>"${API_LOG}" 2>&1 &
    api_pid=$!

    for _ in $(seq 1 60); do
        if curl -fsS -m 2 "${API_URL}/api/v1/health" >/dev/null 2>&1; then
            break
        fi
        if ! kill -0 "${api_pid}" 2>/dev/null; then
            echo "The API failed to start. Last lines of ${API_LOG}:"
            tail -n 20 "${API_LOG}"
            exit 1
        fi
        sleep 1
    done

    if ! curl -fsS -m 2 "${API_URL}/api/v1/health" >/dev/null 2>&1; then
        echo "The API did not become ready within 60s. Last lines of ${API_LOG}:"
        tail -n 20 "${API_LOG}"
        exit 1
    fi
fi

export RAG_API_URL="${API_URL}"
echo "Opening the page on http://localhost:${UI_PORT}  (Ctrl+C to stop everything)"
"${VENV}/streamlit" run app/ui/streamlit_app.py --server.port "${UI_PORT}"
