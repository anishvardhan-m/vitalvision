#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
curl --retry 3 -fsSL https://registry.npmjs.org/@mediapipe/face_mesh/-/face_mesh-0.4.1633559619.tgz -o "$tmp/mesh.tgz"
echo "a65c9a7509560f29e574c026dc6a667d2154617eb3ba0c287db02350de0c116f  $tmp/mesh.tgz" | shasum -a 256 -c -
mkdir -p dist/mesh
tar -xzf "$tmp/mesh.tgz" -C dist/mesh --strip-components=1
curl --retry 3 -fsSL https://www.apache.org/licenses/LICENSE-2.0.txt -o dist/mesh/LICENSE.txt
