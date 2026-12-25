#!/bin/bash
# Installs or updates Sosyal Gözlük on the Pi. A copy is kept in ~/app-rust/bin.
#   bash ~/app-rust/bin/update.sh            newest build of the main branch
#   bash ~/app-rust/bin/update.sh rollback   back to the build before the last update
# Used by the program itself:
#   fetch      only download and check; the last line is "current" or the new build's commit
#   install    switch to the fetched build; goes back by itself if that does not run
#   activate   set up and restart the services
# Faces, voices and settings live in ~/app and are never replaced.
set -euo pipefail
shopt -s inherit_errexit # also stop on errors inside $(fetch)
ROOT="$HOME/app-rust"
DATA="$HOME/app"
REPO="https://github.com/FiNelSa/2026tubitak2204R"
FILE="emo-pi4-arm64.tar.gz"

get() {
  curl -fL --retry 3 --connect-timeout 10 --max-time 240 --no-progress-meter \
    -o "$tmp/$1" "$REPO/releases/download/latest-build/$1"
}

fetch() {
  mkdir -p "$ROOT" "$DATA"
  tmp="$(mktemp -d "$ROOT/fetch.XXXXXX")"
  trap 'rm -rf "$tmp"' EXIT
  get "$FILE.sha256"
  if cmp -s "$tmp/$FILE.sha256" "$ROOT/bin/PACKAGE"; then
    echo "current"
    return
  fi
  get "$FILE"
  (cd "$tmp" && sha256sum --quiet -c "$FILE.sha256")
  rm -rf "$ROOT/bin.new"
  mkdir "$tmp/bin"
  tar xzf "$tmp/$FILE" -C "$tmp/bin"
  EMO_HOME="$DATA" "$tmp/bin/emo" cmd LIST | grep -q '^OK '
  cp "$tmp/$FILE.sha256" "$tmp/bin/PACKAGE"
  mv "$tmp/bin" "$ROOT/bin.new" # only a complete, checked build gets this name
  cat "$ROOT/bin.new/VERSION"
}

install_fetched() {
  if [ ! -d "$ROOT/bin.new" ]; then echo "Nothing has been fetched."; exit 1; fi
  # Without a camera the detector never runs; that is not the new build's fault.
  needed="bt_server"
  if systemctl is-active --quiet emo; then needed="bt_server emo"; fi
  rm -rf "$ROOT/bin.old"
  if [ -d "$ROOT/bin" ]; then mv "$ROOT/bin" "$ROOT/bin.old"; fi
  mv "$ROOT/bin.new" "$ROOT/bin"
  if activate && running $needed; then return; fi
  if [ ! -d "$ROOT/bin.old" ]; then exit 1; fi
  echo "The new build does not run; going back to the earlier one."
  swap
  activate
  exit 1
}

swap() {
  if [ ! -d "$ROOT/bin.old" ]; then echo "There is no earlier build."; exit 1; fi
  rm -rf "$ROOT/bin.swap"
  mv "$ROOT/bin" "$ROOT/bin.swap"
  mv "$ROOT/bin.old" "$ROOT/bin"
  mv "$ROOT/bin.swap" "$ROOT/bin.old"
  # Builds from before this script existed do not contain it.
  if [ ! -f "$ROOT/bin/update.sh" ]; then cp "$ROOT/bin.old/update.sh" "$ROOT/bin/"; fi
}

running() {
  for service in "$@"; do systemctl is-active --quiet "$service" || return 1; done
}

# Every step needs its own "|| return": bash ignores "set -e" inside "if activate".
activate() {
  units="$ROOT/bin/systemd"
  if [ -f "$units/sudoers" ]; then
    sudo visudo -cqf "$units/sudoers" || return 1 # a broken file would lock sudo
    sudo install -m 0440 "$units/sudoers" /etc/sudoers.d/emo || return 1
  fi
  if [ ! -f "$DATA/sounds/hazir.wav" ]; then
    EMO_HOME="$DATA" "$ROOT/bin/emo" gen-voices ||
      echo "WARNING: no voices yet; try again later: cd ~/app && ~/app-rust/bin/emo gen-voices"
  fi
  sudo cp "$units"/*.service /etc/systemd/system/ || return 1
  sudo systemctl daemon-reload || return 1
  sudo systemctl enable --quiet emo bt_server || return 1
  sudo systemctl restart emo bt_server || return 1
  sleep 8
  version="$(cat "$ROOT/bin/VERSION")"
  if running emo bt_server; then
    echo "Running build ${version:0:7}."
  else
    echo "WARNING: a service is not running. Why: journalctl -u emo -u bt_server -n 30 --no-pager"
  fi
}

update() {
  echo "Downloading..."
  result="$(fetch)"
  if [ "$result" = current ]; then echo "Already the newest build."; return; fi
  install_fetched
  pushed="$(git ls-remote "$REPO" refs/heads/main 2>/dev/null | cut -f1 || true)"
  if [ -n "$pushed" ] && [ "$result" != "$pushed" ]; then
    echo "NOTE: the last push (${pushed:0:7}) is not built yet, or its build failed: $REPO/actions"
  fi
}

main() {
  case "${1:-}" in
    "") update ;;
    rollback) swap; activate ;;
    fetch) fetch ;;
    install) install_fetched ;;
    activate) activate ;;
    *) echo "usage: update.sh [rollback]"; exit 1 ;;
  esac
}

# Last line, so that nothing runs from a half-downloaded script or while the file is replaced.
main "$@"; exit
