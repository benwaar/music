#!/usr/bin/env bash
set -euo pipefail

# Prism — dependency checker and setup script
# Run: bash setup.sh

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[0;33m'
NC='\033[0m'

ok=0
warn=0
fail=0

check() {
    local name="$1" cmd="$2" install_hint="$3"
    if command -v "$cmd" &>/dev/null; then
        local ver
        ver=$("$cmd" --version 2>&1 | head -1 || echo "unknown")
        printf "${GREEN}✓${NC} %-14s %s\n" "$name" "$ver"
        ok=$((ok + 1))
    else
        printf "${RED}✗${NC} %-14s not found — %s\n" "$name" "$install_hint"
        fail=$((fail + 1))
    fi
}

echo "Prism — checking dependencies"
echo "=============================="
echo ""

# === pyenv ===

echo "Python toolchain:"
check "pyenv"   "pyenv"   "brew install pyenv or https://github.com/pyenv/pyenv"
check "python3" "python3" "pyenv install 3.11.10"
echo ""

# === Python version via pyenv ===

REQUIRED_VERSION=$(tr -d '[:space:]' < "$SCRIPT_DIR/.python-version")

if command -v pyenv &>/dev/null; then
    eval "$(pyenv init -)"

    if [ -d "$HOME/.pyenv/versions/$REQUIRED_VERSION" ]; then
        printf "${GREEN}✓${NC} %-14s %s installed\n" "python" "$REQUIRED_VERSION"
        ok=$((ok + 1))
    else
        echo "Installing Python $REQUIRED_VERSION via pyenv..."
        pyenv install "$REQUIRED_VERSION"
        printf "${GREEN}✓${NC} %-14s %s installed\n" "python" "$REQUIRED_VERSION"
        ok=$((ok + 1))
    fi

    pyenv local "$REQUIRED_VERSION"
else
    printf "${RED}✗${NC} %-14s pyenv required to manage python version\n" "python $REQUIRED_VERSION"
    fail=$((fail + 1))
fi
echo ""

# === Virtual environment ===

echo "Environment:"
VENV_DIR="$SCRIPT_DIR/.venv"
if [ -d "$VENV_DIR" ]; then
    printf "${GREEN}✓${NC} %-14s %s\n" "venv" "$VENV_DIR"
else
    echo "Creating virtual environment..."
    python3 -m venv "$VENV_DIR"
    printf "${GREEN}✓${NC} %-14s %s (created)\n" "venv" "$VENV_DIR"
fi

source "$VENV_DIR/bin/activate"

"$VENV_DIR/bin/pip" install --upgrade pip --quiet
"$VENV_DIR/bin/pip" install -r requirements.txt --quiet
"$VENV_DIR/bin/pip" install -e ".[dev]" --quiet
printf "${GREEN}✓${NC} %-14s installed\n" "pip deps"
ok=$((ok + 1))
echo ""

# === Package directories ===

echo "Project structure:"
for dir in prism prism/schemas prism/data prism/models prism/viz tests scripts; do
    mkdir -p "$SCRIPT_DIR/$dir"
done

for dir in prism prism/schemas prism/data prism/models prism/viz; do
    [ -f "$SCRIPT_DIR/$dir/__init__.py" ] || touch "$SCRIPT_DIR/$dir/__init__.py"
done
printf "${GREEN}✓${NC} %-14s created\n" "packages"
ok=$((ok + 1))
echo ""

# === Verify imports ===

echo "Verify:"
if "$VENV_DIR/bin/python" -c "import torch; print(f'  PyTorch {torch.__version__}')" 2>/dev/null; then
    ok=$((ok + 1))
else
    printf "${RED}✗${NC} %-14s import failed\n" "torch"
    fail=$((fail + 1))
fi

if "$VENV_DIR/bin/python" -c "import pydantic; print(f'  Pydantic {pydantic.__version__}')" 2>/dev/null; then
    ok=$((ok + 1))
else
    printf "${RED}✗${NC} %-14s import failed\n" "pydantic"
    fail=$((fail + 1))
fi

if "$VENV_DIR/bin/python" -c "import pytest; print(f'  Pytest {pytest.__version__}')" 2>/dev/null; then
    ok=$((ok + 1))
else
    printf "${RED}✗${NC} %-14s import failed\n" "pytest"
    fail=$((fail + 1))
fi
echo ""

# === .gitignore ===

GITIGNORE="$SCRIPT_DIR/.gitignore"
if [ ! -f "$GITIGNORE" ]; then
    cat > "$GITIGNORE" <<'IGNORE'
.venv/
__pycache__/
*.pyc
*.egg-info/
dist/
build/
.mypy_cache/
.pytest_cache/
IGNORE
    printf "${GREEN}✓${NC} %-14s created\n" ".gitignore"
elif ! grep -qF ".venv/" "$GITIGNORE" 2>/dev/null; then
    echo ".venv/" >> "$GITIGNORE"
fi

# === Summary ===

echo "=============================="
printf "  ${GREEN}%d ok${NC}  ${YELLOW}%d optional${NC}  ${RED}%d missing${NC}\n" "$ok" "$warn" "$fail"

if [ "$fail" -gt 0 ]; then
    echo ""
    echo "Fix the missing dependencies above, then re-run: bash setup.sh"
    exit 1
fi

echo ""
echo "Ready. Activate with: source .venv/bin/activate"
