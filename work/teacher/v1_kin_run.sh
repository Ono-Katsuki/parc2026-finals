#!/bin/zsh
# 10/05 夜 Kintsugi 流の回(ユーザーの指示)。① 衝突だけ(v1_col2)で使っていない、R1 の衝突した失敗を基タスクごとに 40 本まで。
# 衝突の 10/25/40/60 step 前を遅い方から試してフロンティアを決め、回復の区間の深さ 0.15/0.5/0.85 からも引き継ぐ(--kin)。候補 20 本。
# 候補の順とノイズは呼び出し側の環境変数(TV1_ORDER / TV1_TNOISE)。出力 work/teacher/v1_kin、終了印 work/logs/tv1_regen_done.log
cd ~/dev/PARC2026_pre
export MUJOCO_GL=glfw PYTHONPATH="$HOME/dev/LIBERO-plus:$HOME/dev/PARC2026_pre" PARC_LIBERO="$HOME/dev/LIBERO-plus" MPLBACKEND=Agg PYTHONUNBUFFERED=1 TV1_FF=1
M=work/logs/tv1_regen_done.log
NSH=${NSH:-2}
echo "$(date '+%m/%d %H:%M') KIN_START NSH=$NSH TV1_ORDER=${TV1_ORDER:-lib} TV1_TNOISE=${TV1_TNOISE:-0}" >> $M
for i in $(seq 0 $((NSH - 1))); do
  ./venv/bin/python work/teacher/teacher_v1.py --stems all --skip-stems "LIVING_ROOM_SCENE1_" --only-collided --kin --kin-scan 10,25,50,mid,dev \
    --exclude-from work/teacher/v1_col2 --per-base 40 --max-cand 20 --shard $i/$NSH --seed 2 --out work/teacher/v1_kin --workdir /tmp/tv1_kin_wd > work/logs/tv1_kin_$i.log 2>&1 &
done
wait
n=$(ls work/teacher/v1_kin/summary_*.json 2>/dev/null | wc -l | tr -d ' ')
[ "$n" = "$NSH" ] || { echo "$(date '+%m/%d %H:%M') KIN_ABORT summary=$n" >> $M; exit 1; }
echo "$(date '+%m/%d %H:%M') KIN_DONE" >> $M
