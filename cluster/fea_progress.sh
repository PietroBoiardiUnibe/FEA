#!/bin/bash
# Progress of all FEA jobs: queue + per run (solver status, total time reached / target, wall clock, last increment).
# Usage: bash ~/fea/jobs/fea_progress.sh
echo "== queue =="; squeue --me -o "%.10i %.32j %.3t %.10M %.10l %.22R"
echo; echo "== runs (target total time: stage-0 0.25 s, force BC 0.60 s, air 0.35 s) =="
for f in ~/fea/runs/SYN_0001/*/*.sta ~/fea/runs/_device/evoque_44_ct/*/*.sta; do
  [ -f "$f" ] || continue
  n=$(basename "$f" .sta); n=$(basename "$f" .sta); T=$(grep -o '"total_s": [0-9.e-]*' "$(dirname "$f")/${n}_info.json" 2>/dev/null | awk '{print $2}'); [ -z "$T" ] && case "$n" in *_air) T=0.35;; *_s0ct) T=0.25;; *) T=0.60;; esac
  l=$(grep -E '^ +[0-9]+ +[0-9.]+E[+-][0-9]+ +[0-9.]+E[+-][0-9]+ ' "$f" | tail -1)
  s=$(grep -oE 'COMPLETED SUCCESSFULLY|NOT BEEN COMPLETED' "$f" | tail -1)
  [ -n "$l" ] && echo "$l" | awk -v n="$n" -v T="$T" -v s="$s" '{printf "%-52s %5.1f %%  inc %-8s total time %.4f / %s  wall %s  %s\n", n, 100*$3/T, $1, $3, T, $4, s}'
done
echo; echo "== results npz =="; ls -la ~/fea/runs/SYN_0001/*/*_results.npz ~/fea/runs/_device/evoque_44_ct/*/*_results.npz 2>/dev/null | awk '{print $5, $9}'
