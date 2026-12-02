#!/usr/bin/env bash
# Forces a clean rerun of everything downstream of the (now-corrected) cGAN
# generation step: features extraction -> catboost classification -> results
# re-extraction. Run ON THE SERVER from the repo root, with the venv active.
#
#   cd /home/joze/time-series-generation
#   source /home/joze/.venv/bin/activate
#   bash rerun_cgan_downstream.sh 2>&1 | tee cgan_downstream_rerun.log
set -euo pipefail

echo "=== 1. Locate cGAN-related node names in pipeline definitions ==="
extract_node_names() {
  # Tolerant of both name="x" and name= "x" spacing styles (this repo has
  # both). Avoids a fixed-width lookbehind so it works regardless of spacing.
  grep -ohiP 'name\s*=\s*"[^"]*cgan[^"]*"' "$1" \
    | sed -E 's/^[[:space:]]*[Nn]ame[[:space:]]*=[[:space:]]*"//; s/"[[:space:]]*$//' \
    | paste -sd, -
}
FEATURE_NODES=$(extract_node_names src/financial_time_series_generation/pipelines/features/pipeline.py || true)
CLASSIFICATION_NODES=$(extract_node_names src/financial_time_series_generation/pipelines/catboost_classification/pipeline.py || true)

echo "features nodes:        ${FEATURE_NODES:-<none found>}"
echo "classification nodes:  ${CLASSIFICATION_NODES:-<none found>}"

if [ -z "$FEATURE_NODES" ] || [ -z "$CLASSIFICATION_NODES" ]; then
  echo "ERROR: could not auto-discover node names (grep found nothing)."
  echo "Paste back the output of:"
  echo "  grep -n -i cgan src/financial_time_series_generation/pipelines/features/pipeline.py"
  echo "  grep -n -i cgan src/financial_time_series_generation/pipelines/catboost_classification/pipeline.py"
  exit 1
fi

# NOTE: no pre-deletion step. Verified by source inspection that neither
# make_features() (classification.py) nor train_catboost() (classification.py)
# have skip-if-exists caching on their outputs -- Kedro's catalog save()
# unconditionally overwrites cgan_data_features*/cgan_catboost_results*
# every time these nodes run, so a fresh rerun is sufficient on its own.
# (Only the *generation* functions -- cGAN_torch.py/STS_torch.py/
# DiffusionTS_torch.py, keyed on {ticker}_synthetic.pkl -- have that pattern,
# and those aren't touched by this script.)

echo
echo "=== 2. Record pre-run mtimes of target files (to verify they actually get rewritten) ==="
TARGETS=$(find data -type f \( -iname "*cgan*.csv" -o -iname "*cgan*catboost_results*.pkl" \) 2>/dev/null)
echo "$TARGETS"
if [ -n "$TARGETS" ]; then
  echo "$TARGETS" | xargs -I{} stat -c '%Y %n' {} > /tmp/cgan_pre_run_mtimes.txt
fi

echo
echo "=== 3. Rerun feature extraction for cGAN (both window sizes) ==="
kedro run --pipeline make_features --nodes "$FEATURE_NODES"

echo
echo "=== 4. Rerun catboost classification for cGAN (both window sizes) ==="
kedro run --pipeline catboost_classification --nodes "$CLASSIFICATION_NODES"

echo
echo "=== 5. Verify target files were actually rewritten (mtime changed) ==="
if [ -f /tmp/cgan_pre_run_mtimes.txt ]; then
  while read -r old_mtime f; do
    new_mtime=$(stat -c '%Y' "$f" 2>/dev/null || echo "MISSING")
    if [ "$new_mtime" = "$old_mtime" ]; then
      echo "  WARNING: $f mtime unchanged ($old_mtime) -- may not have been rewritten"
    else
      echo "  OK: $f rewritten ($old_mtime -> $new_mtime)"
    fi
  done < /tmp/cgan_pre_run_mtimes.txt
fi

echo
echo "=== 6. Re-extract all results (includes cGAN's updated numbers) ==="
python3 extract_catboost_results.py --json results_summary_post_cgan_fix.json

echo
echo "Done. Paste back the full output above (especially step 6's table and any WARNINGs from step 5)."
