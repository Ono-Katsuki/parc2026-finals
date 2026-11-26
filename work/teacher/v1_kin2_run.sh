#!/bin/zsh
# 10/05 夜 K2: ① 衝突だけ(v1_col2)の「達成+衝突」495 本に Kintsugi 流を足す。① の back 25/50 の成否は回し直さず再利用(--kin-known)、
# 同じ t0 の手本は作らない。新しく回すのは back 10・mid・dev と深さ 0.15/0.5/0.85。4 分割: 0,1 は KIN_DONE 後、2,3 は B_DONE 後に始める。
# 出力 work/teacher/v1_kin2、終了印 work/logs/tv1_regen_done.log(K2_DONE / K2_ABORT)
cd ~/dev/PARC2026_pre
export MUJOCO_GL=glfw PYTHONPATH="$HOME/dev/LIBERO-plus:$HOME/dev/PARC2026_pre" PARC_LIBERO="$HOME/dev/LIBERO-plus" MPLBACKEND=Agg PYTHONUNBUFFERED=1 TV1_FF=1 TV1_ORDER=near TV1_TNOISE=0.05
M=work/logs/tv1_regen_done.log
run_shard() {
  ./venv/bin/python work/teacher/teacher_v1.py --stems all --skip-stems "LIVING_ROOM_SCENE1_" --only-collided --r1-done --kin --kin-scan 10,25,50,mid,dev \
    --include-from work/teacher/v1_col2 --kin-known work/teacher/v1_col2 --per-base 60 --max-cand 20 \
    --shard $1/4 --seed 4 --out work/teacher/v1_kin2 --workdir /tmp/tv1_kin2_wd > work/logs/tv1_kin2_$1.log 2>&1
}
( until grep -qE "KIN_DONE|KIN_ABORT" $M; do sleep 60; done; echo "$(date '+%m/%d %H:%M') K2_START 0,1" >> $M; run_shard 0 & run_shard 1 & wait ) &
( until grep -qE "B_DONE|B_ABORT" $M; do sleep 60; done; echo "$(date '+%m/%d %H:%M') K2_START 2,3" >> $M; run_shard 2 & run_shard 3 & wait ) &
wait
n=$(ls work/teacher/v1_kin2/summary_*.json 2>/dev/null | wc -l | tr -d ' ')
[ "$n" = 4 ] && echo "$(date '+%m/%d %H:%M') K2_DONE" >> $M || echo "$(date '+%m/%d %H:%M') K2_ABORT summary=$n" >> $M
