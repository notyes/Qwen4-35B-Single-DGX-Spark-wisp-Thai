#!/usr/bin/env bash
# Render media/header.html to media/header.jpg with headless Chrome (macOS path; set CHROME elsewhere).
set -euo pipefail
cd "$(dirname "$0")"
CHROME=${CHROME:-"/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"}
TMP=$(mktemp -d); trap 'rm -rf "$TMP"' EXIT
"$CHROME" --headless=new --disable-gpu --user-data-dir="$TMP/p" --hide-scrollbars --allow-file-access-from-files \
  --virtual-time-budget=3000 --window-size=1672,941 --force-device-scale-factor=2 \
  --screenshot="$TMP/h.png" "file://$PWD/header.html" >/dev/null 2>&1
python3 -c "from PIL import Image; Image.open('$TMP/h.png').convert('RGB').resize((1672, 941), Image.LANCZOS).save('header.jpg', quality=90, optimize=True)"
echo rendered header.jpg
