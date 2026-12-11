#!/usr/bin/env bash
# Cross-compiles sm-generate (+ shared libs, all ggml CPU variants) for arm64 Android.
#   ANDROID_NDK=/path/to/ndk bench/android/build_android.sh
# Output: dist/android-arm64/{sm-generate,*.so}
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
NDK="${ANDROID_NDK:-${ANDROID_NDK_HOME:-}}"
[ -d "$NDK" ] || { echo "set ANDROID_NDK"; exit 1; }
B="$ROOT/build-android"
cmake -S "$ROOT" -B "$B" -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_TOOLCHAIN_FILE="$NDK/build/cmake/android.toolchain.cmake" \
  -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-28 -DANDROID_STL=c++_shared \
  -DSM_BUILD_TESTS=OFF -DBUILD_SHARED_LIBS=ON -DGGML_NATIVE=OFF \
  -DGGML_BACKEND_DL=ON -DGGML_CPU_ALL_VARIANTS=ON -DGGML_OPENMP=OFF -DGGML_LLAMAFILE=OFF \
  -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_COMMON=OFF
# the CPU variants are MODULE libraries that nothing links against: build them explicitly
VARIANTS=$(cmake --build "$B" --target help | sed -n 's/^\.\.\. \(ggml-cpu-android[^ ]*\).*/\1/p')
cmake --build "$B" -j"$(nproc)" --target sm-generate $VARIANTS
OUT="$ROOT/dist/android-arm64"
rm -rf "$OUT" && mkdir -p "$OUT"
cp "$B/llama-sampler/sm-generate" "$OUT/"
find "$B" -name '*.so' -exec cp {} "$OUT/" \;
cp "$(find "$NDK" -path '*aarch64-linux-android/libc++_shared.so' | head -1)" "$OUT/"
ls -la "$OUT"
