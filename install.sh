#!/bin/bash
# Run on the Pi (or by GitHub Actions): builds the program and puts it in ~/app-rust/bin. Everything stays inside ~/app-rust.
# On the Pi it also sets up and restarts the services. To install a finished build, use update.sh.
set -euo pipefail
cd "$(dirname "$0")"
ROOT="$HOME/app-rust"
ORT=1.31.1
ORT_SHA=5317505e2da99be65f8e2775ba3c2afd6d2961fd78aba1bd8f56159f48820c78
mkdir -p "$ROOT/bin"

if ! command -v cargo >/dev/null; then
  export RUSTUP_HOME="$ROOT/.rustup" CARGO_HOME="$ROOT/.cargo"
  export PATH="$CARGO_HOME/bin:$PATH"
  if ! command -v cargo >/dev/null; then
    curl -fsSL https://sh.rustup.rs | sh -s -- -y --profile minimal --no-modify-path
  fi
fi

if [ ! -f "$ROOT/bin/onnxruntime-LICENSE" ]; then
  tmp="$(mktemp -d)"
  name="onnxruntime-linux-aarch64-$ORT"
  curl -fsSL -o "$tmp/ort.tgz" "https://github.com/microsoft/onnxruntime/releases/download/v$ORT/$name.tgz"
  echo "$ORT_SHA  $tmp/ort.tgz" | sha256sum -c -
  tar xzf "$tmp/ort.tgz" -C "$tmp"
  # Rename instead of overwrite: a running program may have the old library open.
  cp -L "$tmp/$name/lib/libonnxruntime.so" "$ROOT/bin/libonnxruntime.new"
  mv "$ROOT/bin/libonnxruntime.new" "$ROOT/bin/libonnxruntime.so"
  cp "$tmp/$name/ThirdPartyNotices.txt" "$ROOT/bin/onnxruntime-ThirdPartyNotices.txt"
  cp "$tmp/$name/LICENSE" "$ROOT/bin/onnxruntime-LICENSE"
  rm -rf "$tmp"
fi

cargo build --release --locked
# Replacing by rename works even while the old program is running.
cp target/release/emo "$ROOT/bin/emo.new"
mv "$ROOT/bin/emo.new" "$ROOT/bin/emo"
rm -rf "$ROOT/bin/systemd"
cp -r systemd "$ROOT/bin/"
cp update.sh "$ROOT/bin/update.sh.new"
mv "$ROOT/bin/update.sh.new" "$ROOT/bin/update.sh"
echo "${EMO_VERSION:-local}" > "$ROOT/bin/VERSION"
rm -f "$ROOT/bin/PACKAGE" # this is no longer the downloaded build
echo "Installed $ROOT/bin/emo"
if [ -d /run/systemd/system ]; then # not while GitHub builds the package
  bash "$ROOT/bin/update.sh" activate
fi
