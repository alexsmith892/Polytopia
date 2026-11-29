#!/usr/bin/env bash
# Optional GUI build. Requires a Linux Node.js installation (24 LTS recommended).
set -euo pipefail
cd "$(dirname "$0")/../vendor/polytopia-bot/web"
command -v node >/dev/null || { echo 'Install Linux Node.js before building in WSL.' >&2; exit 1; }
npm ci --no-audit --no-fund
npm run build
