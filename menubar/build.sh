#!/bin/bash
# Build "MOSS Studio.app" into /Applications (ad-hoc signed).
set -euo pipefail
cd "$(dirname "$0")"
APP="/Applications/MOSS Studio.app"
BUILD=$(mktemp -d)
swiftc -O -swift-version 5 -parse-as-library -target arm64-apple-macos14 \
  -o "$BUILD/MossStudioMenu" MossStudioMenu.swift
rm -rf "$APP"
mkdir -p "$APP/Contents/MacOS" "$APP/Contents/Resources"
cp Info.plist "$APP/Contents/Info.plist"
mkdir -p "$BUILD/AppIcon.iconset"
for n in 16 32 128 256 512; do
  sips -z $n $n AppIcon-1024.png --out "$BUILD/AppIcon.iconset/icon_${n}x${n}.png" >/dev/null
  sips -z $((n*2)) $((n*2)) AppIcon-1024.png --out "$BUILD/AppIcon.iconset/icon_${n}x${n}@2x.png" >/dev/null
done
iconutil -c icns -o "$APP/Contents/Resources/AppIcon.icns" "$BUILD/AppIcon.iconset"
cp "$BUILD/MossStudioMenu" "$APP/Contents/MacOS/MossStudioMenu"
codesign --force --sign - --identifier io.github.kevinroberts.moss-studio-menu "$APP"
rm -rf "$BUILD"
# Refresh Launch Services and Finder's icon cache for the rebuilt bundle.
/System/Library/Frameworks/CoreServices.framework/Frameworks/LaunchServices.framework/Support/lsregister -f "$APP"
touch "$APP"
echo "Built $APP"
