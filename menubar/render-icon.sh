#!/bin/bash
# Re-render AppIcon-1024.png from Moss-Icon.svg. Uses headless Chrome because macOS's own SVG
# renderer handles some SVG features differently.
# The rounded square is 824 px of the 1024 px canvas (Apple's macOS icon grid).
set -euo pipefail
cd "$(dirname "$0")"
TMP=$(mktemp -d)
cp Moss-Icon.svg "$TMP/"
cat > "$TMP/page.html" <<'HTML'
<!doctype html><html><body style="margin:0;background:transparent">
<img src="Moss-Icon.svg" style="position:absolute;left:0;top:0;width:1024px;height:1024px">
</body></html>
HTML
"/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" --headless=new --disable-gpu --hide-scrollbars \
  --default-background-color=00000000 --window-size=1024,1024 --screenshot="$TMP/icon.png" "file://$TMP/page.html" 2>/dev/null
cp "$TMP/icon.png" AppIcon-1024.png
rm -rf "$TMP"
echo "Wrote $(pwd)/AppIcon-1024.png"
