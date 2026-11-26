#!/bin/bash
# 第6段の 3,000 step が終わった時点で第6段を止め、第7段に差し替える。
#
# 10,000 step（20時間）を打ち切る理由：1,000 step で既に expert の 61.8% が動いており、
# step を 10 倍にしても「動く量」は増えるが「動く方向」の問題は解けない。
# 第7段（損失を実行窓に寄せる）の方が未検証の軸を触る。
#
# ★ 3,000 step の評価が完了する前には絶対に殺さない（6時間の学習が消える）。
set -uo pipefail
cd "$HOME/dev/PARC2026_pre"
EV=work/sft_eval/opt_lr2.5e-5_3000
LOG=work/evalcfg/swap.log

echo "監視開始 $(date '+%m/%d %H:%M:%S')" >> "$LOG"
while true; do
  if ! pgrep -f "run_sft_sweep6.sh" > /dev/null; then
    echo "第6段は既に終了している $(date '+%m/%d %H:%M:%S')" >> "$LOG"; break
  fi
  got=$(ls -1 "$EV"/*.npz 2>/dev/null | wc -l | tr -d ' ')
  if [ "${got:-0}" -ge 40 ] && grep -q "### opt_lr2.5e-5_3000" work/evalcfg/sft_sweep_results.txt; then
    echo "3,000 step の評価完了を確認（npz ${got} 件）。第6段を停止 $(date '+%m/%d %H:%M:%S')" >> "$LOG"
    pkill -f "run_sft_sweep6.sh"
    sleep 5
    # 10,000 step が既に始まっていたら道連れにする
    pkill -f "train_sft_pi05.py --out work/sft_runs/opt_lr2.5e-5_10000"
    sleep 5
    rm -rf work/sft_runs/opt_lr2.5e-5_10000
    break
  fi
  sleep 120
done

echo "第7段を開始 $(date '+%m/%d %H:%M:%S')" >> "$LOG"
exec caffeinate -is ./work/evalcfg/run_sft_sweep7.sh >> work/evalcfg/sweep7.out 2>&1
