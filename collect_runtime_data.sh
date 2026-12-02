#!/usr/bin/env bash
# Gathers real runtime numbers for the paper's runtime table, using the
# verified actual file paths/structures (not guesses). Run ON THE SERVER
# from the repo root, with the venv active:
#
#   cd /home/joze/time-series-generation
#   source /home/joze/.venv/bin/activate
#   bash collect_runtime_data.sh
set -uo pipefail

echo "=== NVG/HVG total runtime logs (CAUTION: key is hardcoded 'window_size_20' ==="
echo "===   regardless of which window was actually run -- may be stale/mislabeled) ==="
echo "--- natural_visibility_graphs_runtime_log.json ---"
cat data/05_synthetic_data/runtime/natural_visibility_graphs_runtime_log.json 2>/dev/null || echo "MISSING"
echo "--- horizontal_visibility_graphs_runtime_log.json ---"
cat data/05_synthetic_data/runtime/horizontal_visibility_graphs_runtime_log.json 2>/dev/null || echo "MISSING"
echo "--- per_ticker_total_times_natural_visibility.json (n entries + sum, for cross-check) ---"
python3 -c "
import json
try:
    d = json.load(open('data/05_synthetic_data/runtime/per_ticker_total_times_natural_visibility.json'))
    print('n_tickers=', len(d), 'sum_sec=', round(sum(d.values()), 2))
except Exception as e:
    print('MISSING/ERROR:', e)
"
echo "--- per_ticker_total_times_horizontal_visibility.json (n entries + sum, for cross-check) ---"
python3 -c "
import json
try:
    d = json.load(open('data/05_synthetic_data/runtime/per_ticker_total_times_horizontal_visibility.json'))
    print('n_tickers=', len(d), 'sum_sec=', round(sum(d.values()), 2))
except Exception as e:
    print('MISSING/ERROR:', e)
"

echo
echo "=== NVMG streaming runtime logs (both window sizes, if present) ==="
ls -la data/05_synthetic_data/runtime/multigraph_runtime_streaming_*_160.json 2>/dev/null
for f in data/05_synthetic_data/runtime/multigraph_runtime_streaming_*_160.json; do
  [ -e "$f" ] && echo "--- $f ---" && cat "$f"
done
echo "--- legacy (non-streaming) multigraph runtime files, if any ---"
ls -la data/05_synthetic_data/runtime/multigraph_runtime_*_160.json 2>/dev/null | grep -v streaming

echo
echo "=== cGAN runtime log (sanity check vs. the 71189.79s/52138.65s we already used) ==="
cat data/05_synthetic_data/runtime/cgan_torch_runtime_log_160.json 2>/dev/null || echo "MISSING"

echo
echo "=== STS: only the total_window_{ws} rows (avoids double-counting per-ticker rows) ==="
python3 -c "
import json
try:
    d = json.load(open('data/05_synthetic_data/sts_torch_runtime_log.json'))
    rows = d.get('column_runtimes', d if isinstance(d, list) else [])
    for r in rows:
        if isinstance(r, dict) and str(r.get('column', '')).startswith('total_window'):
            print(r)
except Exception as e:
    print('MISSING/ERROR:', e)
"

echo
echo "=== VRP (random baseline) runtime log ==="
python3 -c "
import json
try:
    d = json.load(open('data/05_synthetic_data/runtime/random_runtime_log.json'))
    rows = d.get('column_runtimes', [])
    total = sum(r['runtime_sec'] for r in rows)
    print('n_entries=', len(rows), 'total_sec=', round(total, 2))
except Exception as e:
    print('MISSING/ERROR:', e)
"

echo
echo "=== Old logs for TimeGAN / DiffusionTS (never persisted to JSON, only printed) ==="
echo "--- diffusionts_full_run.log (elapsed/total/took lines) ---"
grep -iE "total|elapsed|execution time|took|seconds" diffusionts_full_run.log 2>/dev/null | tail -40
echo "--- nohup.out: size/date + any elapsed/timing lines ---"
ls -la nohup.out 2>/dev/null
grep -iE "total|elapsed|execution time|took|seconds|TimeGAN|DiffusionTS" nohup.out 2>/dev/null | tail -40

echo
echo "Done. Paste back everything above."
