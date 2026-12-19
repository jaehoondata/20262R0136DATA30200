#!/usr/bin/env bash
# Run COLMAP on the same frames used by our pipeline and export a text model.
#
#   bash run_colmap.sh outputs/room/images outputs/room/colmap
#
# Install COLMAP first (macOS: brew install colmap). Settings mirror our pipeline:
# one shared SIMPLE_RADIAL camera and sequential matching with loop detection off.
set -euo pipefail

IMAGES=${1:?usage: run_colmap.sh IMAGE_DIR OUT_DIR}
OUT=${2:?usage: run_colmap.sh IMAGE_DIR OUT_DIR}
mkdir -p "$OUT/sparse" "$OUT/sparse_txt"
DB="$OUT/database.db"
rm -f "$DB"

colmap feature_extractor \
    --database_path "$DB" \
    --image_path "$IMAGES" \
    --ImageReader.single_camera 1 \
    --ImageReader.camera_model SIMPLE_RADIAL \
    --FeatureExtraction.use_gpu 0

colmap sequential_matcher \
    --database_path "$DB" \
    --SequentialMatching.overlap 10 \
    --FeatureMatching.use_gpu 0

colmap mapper \
    --database_path "$DB" \
    --image_path "$IMAGES" \
    --output_path "$OUT/sparse"

# The mapper may create several models (sparse/0, sparse/1, ...); keep the one with most images.
BEST="" BEST_N=-1
for M in "$OUT"/sparse/*/; do
    N=$(colmap model_analyzer --path "$M" 2>&1 | sed -n 's/.*Registered images: \([0-9]*\).*/\1/p' | head -1)
    echo "$M: ${N:-0} registered images"
    if [ "${N:-0}" -gt "$BEST_N" ]; then BEST=$M BEST_N=${N:-0}; fi
done
echo "Using $BEST"

colmap model_converter \
    --input_path "$BEST" \
    --output_path "$OUT/sparse_txt" \
    --output_type TXT

colmap model_analyzer --path "$BEST" 2>&1 | tee "$OUT/model_analyzer.txt"
echo "COLMAP text model: $OUT/sparse_txt"
