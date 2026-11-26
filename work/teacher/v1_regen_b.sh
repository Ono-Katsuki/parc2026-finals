#!/bin/zsh
# 10/05 夜 ② 全種類の回(作り直し)。① 衝突だけ(v1_col2)で試した本を除き、基タスクごとに 40 本・back 15/35。
# 候補の順とノイズは呼び出し側の環境変数で(TV1_ORDER=near|lib、TV1_TNOISE=σ)。出力 work/teacher/v1_full2、終了印 work/logs/tv1_regen_done.log
cd ~/dev/PARC2026_pre
export MUJOCO_GL=glfw PYTHONPATH="$HOME/dev/LIBERO-plus:$HOME/dev/PARC2026_pre" PARC_LIBERO="$HOME/dev/LIBERO-plus" MPLBACKEND=Agg PYTHONUNBUFFERED=1 TV1_FF=1
M=work/logs/tv1_regen_done.log
echo "$(date '+%m/%d %H:%M') B_START TV1_ORDER=${TV1_ORDER:-lib} TV1_TNOISE=${TV1_TNOISE:-0}" >> $M
NSH=${NSH:-4}   # ★ 10/05 夜 Kintsugi 流の回と並べるときは 2
for i in $(seq 0 $((NSH - 1))); do
  ./venv/bin/python work/teacher/teacher_v1.py --stems all --skip-stems "LIVING_ROOM_SCENE1_" --exclude-from work/teacher/v1_col2 --per-base 40 --backs 15,35 \
    --shard $i/$NSH --seed 0 --out work/teacher/v1_full2 --workdir /tmp/tv1_full2_wd > work/logs/tv1_full2_$i.log 2>&1 &
done
wait
n=$(ls work/teacher/v1_full2/summary_*.json 2>/dev/null | wc -l | tr -d ' ')
[ "$n" = "$NSH" ] || { echo "$(date '+%m/%d %H:%M') B_ABORT summary=$n" >> $M; exit 1; }
echo "$(date '+%m/%d %H:%M') B_DONE" >> $M
