#!/bin/zsh
# ★ 11/02 T3 の手本が 10 本未満の椀(box の今夜の回 rim1・rim2 に入っていない 34 課題)に、縁つまみ(teacher_x --rim)で init 4 本ずつ足す(Mac・--vis)。
#   記録 records/2026-10-30/r3x.md。出力 work/pool_t3g1102_m1 → 真っ黒の点検 → HF katsukiono/parc2026-box の t3pools/pool_t3g1102_m1(次の箱の r3t3m_data.sh が拾う)。
#   nohup zsh work/mac_rim_depth.sh > work/logs/mac_rim_depth.out 2>&1 &
cd ~/dev/PARC2026_pre
export MUJOCO_GL=glfw PYTHONPATH="$HOME/dev/LIBERO-plus:$HOME/dev/PARC2026_pre" PARC_LIBERO="$HOME/dev/LIBERO-plus" MPLBACKEND=Agg PYTHONUNBUFFERED=1 TV1_FF=1 TV1_TNOISE=0.05 TX_XSCENE=1 TX_BLACK_REDRAW=6 MAGICK_HOME=/opt/homebrew
L=work/evalcfg/t3_mac_depth_1102.txt; INIT=work/t3_grid_init_m1102; OUT=work/pool_t3g1102_m1; NSH=3
mkdir -p $INIT work/logs
echo "$(date '+%m/%d %H:%M') init を作る($(grep -c . $L) 課題)"
for i in $(seq 0 $((NSH - 1))); do
  awk -v i=$i -v n=$NSH '(NR - 1) % n == i' $L > work/logs/m1102_init_$i.txt
  ./venv/bin/python work/make_init_grid.py --tasks-file work/logs/m1102_init_$i.txt --out $INIT --n 4 --tries 60 --seed 31 --only-missing --scan --borrow > work/logs/m1102_init_$i.log 2>&1 &
done
wait
ONLY=$(ls $INIT | sed 's/\.pruned_init$//' | grep -xFf $L | paste -sd'|' -)
echo "$(date '+%m/%d %H:%M') init $(echo $ONLY | tr '|' '\n' | grep -c .) 課題 → 先生 $NSH 本"
for i in $(seq 0 $((NSH - 1))); do
  ./venv/bin/python work/teacher/teacher_x.py --tasks work/t3_grid --exclude-bench /nonexistent --mech "A|D|E" --only "$ONLY" \
    --inits 4 --vis --vis-force --init-dir $INIT --seed $((6600 + i)) --shard $i/$NSH --out $OUT --rim > work/logs/m1102_tx_$i.log 2>&1 &
done
wait
echo "$(date '+%m/%d %H:%M') 手本 $(ls $OUT/*.npz 2>/dev/null | wc -l) 本"
echo "MAC_RIM_DEPTH_DONE"
