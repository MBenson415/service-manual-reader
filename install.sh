#!/bin/bash
# Install script for Service Manual Reader
# Sets up: Quick Action (Finder right-click) + MCP server (Claude Desktop)

set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
SERVICES_DIR="$HOME/Library/Services"
CLAUDE_CONFIG="$HOME/Library/Application Support/Claude/claude_desktop_config.json"
UV_PATH="$HOME/.local/bin/uv"
# Keep the venv outside iCloud-synced folders: offloaded ("dataless") files
# make imports so slow that Claude Desktop times out on initialize.
VENV_DIR="$HOME/.venvs/service-manual-reader"

echo "=== Service Manual Reader Installer ==="
echo ""

# --- 1. Install Quick Action ---
echo "[1/3] Installing Finder Quick Action..."
mkdir -p "$SERVICES_DIR"
cp -R "$SCRIPT_DIR/Extract for Claude.workflow" "$SERVICES_DIR/"
echo "  ✓ Quick Action installed. Right-click any PDF → Quick Actions → Extract for Claude"
echo ""

# --- 2. Install Python dependencies ---
echo "[2/3] Installing Python dependencies..."
if command -v "$UV_PATH" &>/dev/null; then
    echo "  Using uv..."
    cd "$SCRIPT_DIR/mcp-server"
    UV_PROJECT_ENVIRONMENT="$VENV_DIR" "$UV_PATH" sync --frozen 2>&1 | tail -1
else
    echo "  uv not found, using pip..."
    pip3 install -r "$SCRIPT_DIR/requirements.txt" 2>&1 | tail -1
fi
echo "  ✓ Dependencies installed"
echo ""

# --- 3. Configure Claude Desktop MCP ---
echo "[3/3] Configuring Claude Desktop MCP server..."
if [ -f "$CLAUDE_CONFIG" ]; then
    # Check if mcpServers key already exists
    if python3 -c "
import json, sys
with open('$CLAUDE_CONFIG') as f:
    config = json.load(f)
if 'mcpServers' not in config:
    config['mcpServers'] = {}
existing_env = dict(config['mcpServers'].get('service-manual-reader', {}).get('env') or {})
import os
for key_name in ('ANTHROPIC_API_KEY', 'MOUSER_API_KEY', 'MOUSER_SEARCH_API_KEY', 'MOUSER_ORDER_API_KEY'):
    val = os.environ.get(key_name, '').strip()
    if val:
        existing_env[key_name] = val
server_config = {
    'command': '$VENV_DIR/bin/python',
    'args': ['$SCRIPT_DIR/mcp-server/main.py']
}
if existing_env:
    server_config['env'] = existing_env
config['mcpServers']['service-manual-reader'] = server_config
with open('$CLAUDE_CONFIG', 'w') as f:
    json.dump(config, f, indent=2)
print('  ✓ MCP server added to Claude Desktop config')
" 2>/dev/null; then
        :
    else
        echo "  ⚠ Could not update Claude Desktop config automatically."
        echo "  Add this to $CLAUDE_CONFIG manually:"
        echo ""
        echo '  "mcpServers": {'
        echo '    "service-manual-reader": {'
        echo "      \"command\": \"$VENV_DIR/bin/python\","
        echo "      \"args\": [\"$SCRIPT_DIR/mcp-server/main.py\"]"
        echo '    }'
        echo '  }'
    fi
else
    echo "  ⚠ Claude Desktop config not found at $CLAUDE_CONFIG"
    echo "  Install Claude Desktop first, then re-run this script."
fi

echo ""
echo "=== Installation Complete ==="
echo ""
echo "Usage:"
echo "  Finder:  Right-click PDF → Quick Actions → Extract for Claude"
echo "  Claude:  Ask Claude to 'search for the Pioneer SX-750 service manual'"
echo "  CLI:     python3 $SCRIPT_DIR/convert.py <path-to-pdf>"
echo ""
echo "Extracted manuals go to: /Users/marshallbenson/Desktop/Desktop - Marshall’s MacBook Air/Benchmark Audio Repair/Schematics/"
echo ""
echo "⚠ Restart Claude Desktop to pick up the MCP server."
