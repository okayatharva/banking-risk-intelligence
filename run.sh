
#!/usr/bin/env bash
# Usage: bash run.sh
set -e

cd "$(dirname "$0")"

if ! command -v python3 >/dev/null 2>&1; then
    echo "Python 3.10+ is required."
    exit 1
fi

python3 -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)' || {
    echo "Python 3.10+ is required."
    exit 1
}

if [ ! -x ".venv/bin/python" ]; then
    echo "Creating project virtual environment..."
    python3 -m venv .venv
fi

PYTHON=".venv/bin/python"

if ! cmp -s requirements.txt .venv/installed.txt 2>/dev/null; then
    echo "Installing project dependencies..."
    "$PYTHON" -m pip install -r requirements.txt
    cp requirements.txt .venv/installed.txt
fi

echo "Starting Banking Risk Intelligence..."
exec "$PYTHON" -m streamlit run app.py
