#!/bin/bash
# Run from the PC: copies this folder to the Pi and works there.
#   ./dev.sh test --release   run the tests
#   ./dev.sh install          build and install (does not switch versions)
set -euo pipefail
cd "$(dirname "$0")"
PI="${PI:-pi@emo.local}"
case "${1:-}" in
  install) run="bash install.sh" ;;
  *) run=". ~/app-rust/env && cargo $*" ;;
esac
tar cf - --exclude=target --exclude=.git --exclude=android --exclude=graphify-out . |
  ssh "$PI" "mkdir -p ~/app-rust/src-tree && cd ~/app-rust/src-tree && rm -rf src && tar xmf - && $run 2>&1"
