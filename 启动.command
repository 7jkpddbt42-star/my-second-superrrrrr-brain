#!/bin/bash
# ==============================================
#  My Second Brain - Launcher (macOS)
# ==============================================
#  Usage: double-click or run in terminal:
#    chmod +x 启动.command
#    ./启动.command
# ==============================================

cd "$(dirname "$0")"

echo "=============================================="
echo "  My Second Brain - Private Knowledge Base"
echo "=============================================="
echo ""

# Check Python 3 (macOS: python3)
PYTHON=$(which python3 2>/dev/null)
if [ -z "$PYTHON" ]; then
    PYTHON=$(which python 2>/dev/null)
fi

if [ -z "$PYTHON" ]; then
    echo "[ERROR] Python not found."
    echo "  Install from: https://www.python.org/downloads/"
    echo ""
    read -p "Press Enter to exit..."
    exit 1
fi

echo "[OK] $($PYTHON --version)"

# Launch (app.py auto-installs missing deps)
echo "[STARTING] Launching application..."
echo ""
$PYTHON app.py

if [ $? -ne 0 ]; then
    echo ""
    echo "[ERROR] Launch failed."
    read -p "Press Enter to exit..."
fi
