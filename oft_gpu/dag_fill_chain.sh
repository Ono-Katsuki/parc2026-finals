#!/bin/bash
# ★ 11/01 DAgger の後段(records/2026-10-30/r3x.md「詰めの DAgger」): 先生の出力 → 通しの手本(r3_build_fill.py、back が最小の成功 1 本)
#   → 平滑化(r3_smooth_sel.sh、σ 2.5 → 1.5 → 1.0・採点の条件で再生して成功だけ ppds<k>_i0 へ)を組ごとに順に。
#   組 = <先生の出力名(r3gen の下)>:<元の記録 dir($P の下)>:<通しの手本の名前(r3gen の下)>:<ppds の最初の番号>
#   usage: setsid nohup bash ~/r3x/dag_fill_chain.sh <組> ... >> ~/data/parc/dag_fill_chain.log 2>&1 < /dev/null &
#   例: dag_fill_chain.sh dagt1_tchr_dag_t1_roll_pri:r3gen/dagt1_roll:dagt1_fill_pri:23 dagt2_tchr_memE:results/r3_r3t2mc200000_memE:dagt2_fill_memE:26
#   SM_PAR(既定 4)= 平滑化の再生の並列。
set -uo pipefail
P=$HOME/data/parc; PY=$HOME/venv_parc/bin/python
say() { echo "$(date '+%m/%d %H:%M') dag_fill: $*"; }
for spec in "$@"; do
  IFS=: read -r T SRC NM K <<< "$spec"
  [ -n "$K" ] || { say "★ 組の形が違う: $spec"; continue; }
  say "$T → $NM(元 $SRC)→ ppds$K〜"
  "$PY" /work/kit/oft_gpu/r3_build_fill.py "$P/r3gen/$T" "$P/$SRC" "$P/r3gen/$NM" | tail -4
  n=$(ls "$P/r3gen/$NM" 2>/dev/null | grep -c 'npz$'); say "$NM: 通しの手本 $n 本"
  [ "$n" -gt 0 ] || continue
  bash ~/r3x/r3_smooth_sel.sh "$NM" "$K" "${SM_PAR:-4}"
  say "$NM の平滑化おわり"
done
say "DAG_FILL_DONE"
