#!/usr/bin/env bash

# Package an FFmpeg<8 runtime for torchcodec 0.8.0.  The output contains the
# ffmpeg executable and all non-core shared libraries reachable from it.  The
# target worker is expected to provide glibc, CUDA, and the standard C/C++
# runtime; bundling those would make the archive less portable and can break
# the worker's driver ABI.

set -Eeuo pipefail
trap 'rc=$?; echo "[package-ffmpeg] failed at line $LINENO: $BASH_COMMAND (exit $rc)" >&2' ERR

if [[ "$#" -lt 1 || "$#" -gt 2 ]]; then
    echo "Usage: $0 <output.tar.zst|output.tar.gz|output.tar> [ffmpeg-path]" >&2
    exit 2
fi

output="$1"
ffmpeg_bin="${2:-$(command -v ffmpeg || true)}"
[[ -n "$ffmpeg_bin" && -x "$ffmpeg_bin" ]] || {
    echo "[package-ffmpeg] executable not found: ${ffmpeg_bin:-ffmpeg}" >&2
    exit 2
}

version_line="$($ffmpeg_bin -version 2>&1 | sed -n '1p')"
major="$(sed -nE 's/^ffmpeg version ([0-9]+).*/\1/p' <<<"$version_line")"
[[ -n "$major" && "$major" -lt 8 ]] || {
    echo "[package-ffmpeg] requires FFmpeg 4-7, got: $version_line" >&2
    exit 2
}

stage="$(mktemp -d "${TMPDIR:-/tmp}/g1-ffmpeg-runtime.XXXXXX")"
cleanup() {
    rm -rf "$stage"
}
trap cleanup EXIT
mkdir -p "$stage/bin" "$stage/lib"
cp -L "$ffmpeg_bin" "$stage/bin/ffmpeg"

# Resolve dependencies recursively. ldd reports the concrete SONAME path, so
# flattening into one lib directory is sufficient for LD_LIBRARY_PATH lookup.
declare -A queued=()
queue=("$ffmpeg_bin")
is_core_library() {
    case "$(basename "$1")" in
        linux-vdso.so.*|ld-linux*.so.*|libc.so.*|libm.so.*|libdl.so.*|libpthread.so.*|\
        librt.so.*|libresolv.so.*|libutil.so.*|libgcc_s.so.*|libstdc++.so.*)
            return 0
            ;;
    esac
    return 1
}

is_worker_library() {
    case "$(basename "$1")" in
        libOpenCL.so.*|libcuda.so.*|libnvidia*.so.*)
            return 0
            ;;
    esac
    [[ "$1" == /usr/local/cuda/* ]]
}

while ((${#queue[@]})); do
    current="${queue[0]}"
    queue=("${queue[@]:1}")
    [[ -n "${queued[$current]+yes}" ]] && continue
    queued["$current"]=1

    while IFS= read -r dependency; do
        [[ -n "$dependency" && -f "$dependency" ]] || continue
        is_core_library "$dependency" && continue
        is_worker_library "$dependency" && continue
        target="$stage/lib/$(basename "$dependency")"
        if [[ ! -e "$target" ]]; then
            cp -L "$dependency" "$target"
        fi
        [[ -n "${queued[$dependency]+yes}" ]] || queue+=("$dependency")
    done < <(ldd "$current" 2>/dev/null | sed -nE 's/.*=> (\/[^ ]+) \(.*/\1/p; s/^\s*(\/[^ ]+) \(.*/\1/p' | sort -u)
done

mkdir -p "$(dirname "$output")"
case "$output" in
    *.tar.zst|*.tzst)
        zstd_bin="${ZSTD_BIN:-$(command -v zstd || true)}"
        [[ -n "$zstd_bin" && -x "$zstd_bin" ]] || {
            echo "[package-ffmpeg] zstd is required for $output; set ZSTD_BIN" >&2
            exit 2
        }
        tar -C "$stage" -cf - . | "$zstd_bin" -T0 -19 -o "$output"
        ;;
    *.tar.gz|*.tgz)
        tar -C "$stage" -czf "$output" .
        ;;
    *.tar)
        tar -C "$stage" -cf "$output" .
        ;;
    *)
        echo "[package-ffmpeg] output must end in .tar.zst, .tar.gz, or .tar" >&2
        exit 2
        ;;
esac

echo "[package-ffmpeg] packaged $version_line -> $output"
du -h "$output"
