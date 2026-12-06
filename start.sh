#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"

case "${1:-}" in
  '') ;;
  -h|--help)
    printf '%s\n' 'Usage: ./start.sh (Wisp Thai + DFlash2; context 131072 by default)' \
      'First setup: bash wisp.sh prepare' 'Logs: bash wisp.sh logs | Stop: bash wisp.sh stop'
    exit 0
    ;;
  *) printf '%s\n' 'Usage: ./start.sh (no arguments)' >&2; exit 1 ;;
esac

export WISP_VARIANT=thai WISP_DFLASH=1
export WISP_CONTEXT="${WISP_CONTEXT:-131072}"
exec bash ./wisp.sh fast-start
