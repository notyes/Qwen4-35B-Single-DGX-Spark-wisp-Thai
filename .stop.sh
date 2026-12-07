#!/usr/bin/env bash
set -euo pipefail

if (( $# )); then
  if [[ $# == 1 && ( $1 == -h || $1 == --help ) ]]; then
    printf '%s\n' 'Usage: ./.stop.sh (stop only Wisp Thai)'
    exit 0
  fi
  printf '%s\n' 'Usage: ./.stop.sh (no arguments)' >&2
  exit 2
fi

cd -- "$(dirname -- "$(readlink -f -- "$0")")"
exec bash ./wisp.sh stop
