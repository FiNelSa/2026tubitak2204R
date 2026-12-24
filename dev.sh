#!/bin/bash
# Run from the PC: copies this folder to the Pi and works there.
#   ./dev.sh test --release   run the tests
#   ./dev.sh install          build and install (does not switch versions)
#   ./dev.sh package          install, then fetch the release files into dist/
set -euo pipefail
cd "$(dirname "$0")"
PI="${PI:-pi@emo.local}"
NAME=emo-pi4-arm64.tar.gz
case "${1:-}" in
  install | package) run="bash install.sh" ;;
  *) run=". ~/app-rust/env && cargo $*" ;;
esac
tar cf - --exclude=target --exclude=.git --exclude=dist . |
  ssh "$PI" "mkdir -p ~/app-rust/src-tree && cd ~/app-rust/src-tree && rm -rf src && tar xmf - && $run 2>&1"
if [ "${1:-}" = package ]; then
  mkdir -p dist
  ssh "$PI" "tar czf - -C ~/app-rust/bin ." > "dist/$NAME"
  (cd dist && sha256sum "$NAME" > "$NAME.sha256")
  ls -l dist
fi
