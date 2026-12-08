#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BACKEND_DIR="$ROOT_DIR/backend"
FRONTEND_DIR="$ROOT_DIR/frontend"
VENV_DIR="$ROOT_DIR/.venv"

# Colors for output
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m'

info()  { echo -e "${GREEN}[Knowlex]${NC} $*"; }
warn()  { echo -e "${YELLOW}[Knowlex]${NC} $*"; }
error() { echo -e "${RED}[Knowlex]${NC} $*" >&2; }

# 1. Virtual environment setup
if [ ! -d "$VENV_DIR" ]; then
    info "Creating Python virtual environment at $VENV_DIR..."
    python3 -m venv "$VENV_DIR"
fi

# shellcheck disable=SC1091
source "$VENV_DIR/bin/activate"

# Install dependencies if uvicorn is not yet installed
if ! command -v uvicorn >/dev/null 2>&1; then
    info "Installing backend dependencies..."
    pip install --upgrade pip
    pip install -e "$BACKEND_DIR[dev]"
fi

# 2. Ensure .env exists
if [ ! -f "$BACKEND_DIR/.env" ]; then
    info "Creating backend/.env from .env.example..."
    cp "$BACKEND_DIR/.env.example" "$BACKEND_DIR/.env"
fi

# 3. Optional modes: ./run.sh test | ./run.sh ui
if [ "${1:-}" = "test" ]; then
    info "Running test suite..."
    cd "$BACKEND_DIR"
    exec python -m pytest tests/ -v
fi

if [ "${1:-}" = "ui" ]; then
    info "Starting Knowlex React UI at http://localhost:5173"
    cd "$ROOT_DIR/frontend"
    if [ ! -d "node_modules" ]; then
        info "Installing React dependencies..."
        npm install
    fi
    exec npm run dev
fi

if [ "${1:-}" = "seed" ]; then
    shift
    info "Seeding Knowlex with curated AI/ML/LLM/RAG papers..."
    exec python "$ROOT_DIR/scripts/seed_papers.py" "$@"
fi

# 4. Start PostgreSQL via Docker if not already accepting connections
check_postgres() {
    python3 -c "
import os, sys, psycopg2
from dotenv import dotenv_values

env = dotenv_values('$BACKEND_DIR/.env')
dsn = env.get('DATABASE_URL_SYNC', 'postgresql://knowlex:knowlex_dev_pass@localhost:5432/knowlex')
try:
    conn = psycopg2.connect(dsn, connect_timeout=2)
    conn.close()
    sys.exit(0)
except Exception:
    sys.exit(1)
"
}

if ! check_postgres; then
    if command -v docker >/dev/null 2>&1; then
        info "Starting PostgreSQL & Qdrant containers..."
        if docker compose version >/dev/null 2>&1; then
            docker compose -f "$ROOT_DIR/docker-compose.yml" up db qdrant -d
        elif command -v docker-compose >/dev/null 2>&1; then
            docker-compose -f "$ROOT_DIR/docker-compose.yml" up db qdrant -d
        else
            error "Docker Compose not found. Please start PostgreSQL on port 5432 manually."
            exit 1
        fi

        info "Waiting for PostgreSQL to accept connections..."
        for i in $(seq 1 30); do
            if check_postgres; then
                info "PostgreSQL is ready."
                break
            fi
            if [ "$i" -eq 30 ]; then
                error "Timed out waiting for PostgreSQL on port 5432."
                exit 1
            fi
            sleep 1
        done
    else
        warn "PostgreSQL is not running on port 5432 and Docker is not installed."
        warn "Please ensure PostgreSQL is running and configured in backend/.env."
    fi
else
    info "PostgreSQL is already running on port 5432."
fi

# 4b. Ensure Qdrant is running on port 6333
check_qdrant() {
    python3 -c "
import socket, sys
s = socket.socket()
s.settimeout(1)
try:
    s.connect(('127.0.0.1', 6333))
    sys.exit(0)
except Exception:
    sys.exit(1)
finally:
    s.close()
"
}

if ! check_qdrant; then
    if command -v docker >/dev/null 2>&1; then
        info "Starting Qdrant vector database container..."
        if docker compose version >/dev/null 2>&1; then
            docker compose -f "$ROOT_DIR/docker-compose.yml" up qdrant -d
        elif command -v docker-compose >/dev/null 2>&1; then
            docker-compose -f "$ROOT_DIR/docker-compose.yml" up qdrant -d
        fi
    else
        warn "Qdrant is not running on port 6333 and Docker is not installed."
    fi
else
    info "Qdrant is already running on port 6333."
fi

# 5. Start FastAPI backend (and React frontend unless mode is 'api')
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8000}"

start_uvicorn() {
    cd "$BACKEND_DIR"
    if [ "${RELOAD:-0}" = "1" ]; then
        uvicorn app.main:app --reload --reload-dir app --host "$HOST" --port "$PORT"
    else
        uvicorn app.main:app --host "$HOST" --port "$PORT"
    fi
}

if [ "${1:-}" = "api" ]; then
    info "Starting Knowlex API server at http://localhost:${PORT}"
    info "Swagger docs: http://localhost:${PORT}/docs"
    cd "$BACKEND_DIR"
    if [ "${RELOAD:-0}" = "1" ]; then
        exec uvicorn app.main:app --reload --reload-dir app --host "$HOST" --port "$PORT"
    else
        exec uvicorn app.main:app --host "$HOST" --port "$PORT"
    fi
fi

BACKEND_PID=""
FRONTEND_PID=""

cleanup() {
    info "Shutting down Knowlex services..."
    [ -n "$FRONTEND_PID" ] && kill "$FRONTEND_PID" 2>/dev/null || true
    [ -n "$BACKEND_PID" ] && kill "$BACKEND_PID" 2>/dev/null || true
    wait 2>/dev/null || true
}
trap cleanup INT TERM EXIT

info "Starting Knowlex API server at http://localhost:${PORT}"
info "Swagger docs: http://localhost:${PORT}/docs"
start_uvicorn &
BACKEND_PID=$!

if command -v npm >/dev/null 2>&1 && [ -d "$FRONTEND_DIR" ]; then
    cd "$FRONTEND_DIR"
    if [ ! -d "node_modules" ]; then
        info "Installing React dependencies..."
        npm install
    fi
    info "Starting Knowlex React UI at http://localhost:5173"
    npm run dev &
    FRONTEND_PID=$!
    wait -n "$BACKEND_PID" "$FRONTEND_PID"
else
    warn "npm not found or frontend/ missing; running backend only."
    wait "$BACKEND_PID"
fi
