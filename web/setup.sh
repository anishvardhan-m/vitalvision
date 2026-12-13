#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
mkdir -p dist/mesh
curl -fsSL https://registry.npmjs.org/@mediapipe/face_mesh/-/face_mesh-0.4.1633559619.tgz | tar -xz -C dist/mesh --strip-components=1
curl -fsSL https://www.apache.org/licenses/LICENSE-2.0.txt -o dist/mesh/LICENSE.txt
