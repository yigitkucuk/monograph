#!/usr/bin/env bash
set -euo pipefail

# ScrollFoliate v6.2 one-command judge reproducibility wrapper.
# Runs local verification (C99 -Wall -Wextra, Marrow formal proofs, native +
# pure-NumPy + villa + CLI pytest, AST zero-shared check, compliance audit,
# and live JSON-backed scorecard) and prints copy-pasteable end-to-end commands
# for global-k12 whole-scroll unwrapping, fit_spiral.py, render-strip,
# export-pcl, and vc_render.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TRACK_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
REPO_ROOT="$(cd "${TRACK_ROOT}/../../.." && pwd)"

if [[ -x "${REPO_ROOT}/.vesuvius-cache/venv/bin/python" ]]; then
  PYTHON_BIN="${REPO_ROOT}/.vesuvius-cache/venv/bin/python"
else
  PYTHON_BIN="${PYTHON:-python3}"
fi

print_commands() {
  cat <<'EOF'

========================================================================
ScrollFoliate v6.2 — Copy-Pasteable End-to-End Commands (geometry-only)
========================================================================

# 1. Single-Global-3D-K12 whole-scroll unwrap (emits windings/, certificate.tif,
#    umbilicus.json, and vc_pointcollections v1 relative_windings.json):
recto-snap whole-scroll \
  --scroll PHerc0139 \
  --global-k12 \
  --min-cert 90 \
  --out outputs/v62_PHerc0139

# 2. ScrollPrize fit_spiral.py consuming ScrollFoliate v6.2 PCL constraints:
python /path/to/ScrollPrize/volume-cartographer/scripts/fit_spiral.py \
  --points outputs/v62_PHerc0139/relative_windings.json \
  --umbilicus outputs/v62_PHerc0139/umbilicus.json \
  --out outputs/v62_PHerc0139/spiral_fit.json

# 3. Geometry-only auto-contrasted CT papyrus-fiber strip PNG (safe on ALL scrolls):
recto-snap render-strip \
  --mesh outputs/v62_PHerc0139/windings/w042 \
  --ct s3://vesuvius-challenge-open-data/PHerc0139/volumes/20230702185753.zarr \
  --level 0 \
  --slab-offsets -1 0 1 \
  --scroll PHerc0139 \
  --out figures/pherc0139_w042_ct_strip.png

# 4. Multi-tool PCL winding exporter (scrollfoliate | spirafolia | sheetwalk | turncount):
recto-snap export-pcl \
  --windings outputs/v62_PHerc0139/windings \
  --umbilicus outputs/v62_PHerc0139/umbilicus.json \
  --tool auto \
  --sense 1 \
  --min-cert 90 \
  --z-step 64 \
  --n-rays 32 \
  --out outputs/v62_PHerc0139/relative_windings_exported.json

# 5. ScrollPrize vc_render surface texture rendering (if vc_render is installed):
vc_render \
  -v /path/to/PHerc0139.volpkg/volumes/20230702185753.zarr \
  -s outputs/v62_PHerc0139/windings/w042 \
  -o outputs/v62_PHerc0139/renders/w042 \
  --scale 1.0 \
  --chunk-size 128

EOF
}

if [[ "${1:-}" == "--commands-only" ]]; then
  print_commands
  exit 0
fi

cd "${TRACK_ROOT}"
"${PYTHON_BIN}" "${TRACK_ROOT}/benchmarks/verify_all_v62.py" "$@"
print_commands
