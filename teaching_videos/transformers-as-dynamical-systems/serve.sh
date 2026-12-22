#!/usr/bin/env bash
# Serve the film locally. ES modules need http://, not file://.
cd "$(dirname "$0")"
exec python3 tools/devserver.py "${1:-8123}"
