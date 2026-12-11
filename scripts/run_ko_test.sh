#!/usr/bin/env bash
# Run every model we can run ourselves on the Korean AI-labelled Test split
# (speech_leaderboard v4), then compute metrics and the extras report.
#   HF_DATASET=gimghoon/ko-eot-bench-test bash scripts/run_ko_test.sh
set -euo pipefail
cd "$(dirname "$0")/.."
DS=${HF_DATASET:-gimghoon/ko-eot-bench-test}
OUT=${OUT:-output}
PY=${PY:-.venv/bin/python}
HARNESS=${HARNESS:-.venv/bin/eot-harness}
# local batch models
for A in \
  eot_harness.smart_turn_adapter:SmartTurnAudioAdapter \
  eot_harness.smart_turn_ko_adapter:SmartTurnKoAdapter \
  eot_harness.livekit_turn_detector_mini_adapter:LiveKitTurnDetectorMiniAdapter; do
  $HARNESS predict --path "$DS" --name ko --split test --adapter "$A" --batch-size 64 --output-dir "$OUT"
done
# LiveKit Turn Detector v1.1 runs only in LiveKit's cloud (needs LIVEKIT_API_KEY / LIVEKIT_API_SECRET)
if [ -n "${LIVEKIT_API_KEY:-}" ]; then
  $HARNESS predict-streaming --path "$DS" --name ko --split test \
    --adapter eot_harness.livekit_turn_detector_adapter:LiveKitTurnDetectorAdapter --output-dir "$OUT"
fi
if [ -n "${GEMINI_API_KEY:-}${GOOGLE_API_KEY:-}" ] && [ -z "${SKIP_GEMINI:-}" ]; then
  $HARNESS predict-streaming --path "$DS" --name ko --split test \
    --adapter eot_harness.gemini_live_adapter:GeminiLiveAdapter --output-dir "$OUT"
fi
SPAN="$OUT/${DS//\//__}__test__min_silence_100ms/ko"
for R in "$SPAN"/*/; do
  [ -f "$R/predictions.parquet" ] && [ ! -f "$R/metrics/summary.json" ] && \
    $HARNESS compute-metrics --predictions "$R/predictions.parquet" --output-dir "$R/metrics"
done
PARQ=$($PY -c "from huggingface_hub import hf_hub_download as d; print(d('$DS', 'data/ko/test-00000-of-00001.parquet', repo_type='dataset'))")
$PY scripts/tag_ko_pauses.py --dataset "$PARQ" --span-set "$SPAN/span_set.parquet" --out "$SPAN/tags.parquet"
$PY -m eot_harness.extras "$SPAN" --tags "$SPAN/tags.parquet" --n-boot 1000 --pairs
$HARNESS compare-models "$SPAN"
echo "done: $SPAN"
