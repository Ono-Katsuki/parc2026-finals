#!/bin/zsh
# 10/04 夜: 先生 v0c を R1 の失敗に、引き継ぎを早めて(--back 25 / 35 = R1 が閉じる 25・35 step 前)もう一周 → 近づく途中の判断の DPO の組。
# back=15 の組は 367(1 組を 9k step で約 45 回使い回す計算)→ 3 倍に。3 本並列、終わりに TEACHER_B2535_DONE。
cd ~/dev/PARC2026_pre
export MUJOCO_GL=glfw PYTHONPATH="$HOME/dev/LIBERO-plus:$HOME/dev/PARC2026_pre" PARC_LIBERO="$HOME/dev/LIBERO-plus" PARC_EVAL=0
V=(--which fail --n 99999 --mag-scale 1.5 --cont 1 --near 0.03 --floor 0.3 --tol-mid 0.04)
run() {  # run <back> <tag> <pool> <family>
  ./venv/bin/python work/teacher/teacher_v0.py --back $1 --pools work/$3 --family $4 --out work/teacher/full_b$1_$2 --workdir /tmp/teacher_wd_b$1_$2 $V > work/logs/teacher/full_b$1_$2.log 2>&1
}
( for b in 25 35; do run $b t12_sp pool_mac_t12 spatial; run $b deep_ob pool_mac_t12_deep object; done; echo "WORKER_DONE A" >> work/logs/teacher/full_b2535.log ) &
( for b in 25 35; do run $b rb_sp pool_mac_t12_rb spatial; run $b deep_sp pool_mac_t12_deep spatial; run $b t12_ob pool_mac_t12 object; done; echo "WORKER_DONE B" >> work/logs/teacher/full_b2535.log ) &
( for b in 25 35; do run $b rb_ob pool_mac_t12_rb object; done; echo "WORKER_DONE C" >> work/logs/teacher/full_b2535.log ) &
wait
echo "TEACHER_B2535_DONE $(date '+%m/%d %H:%M')" >> work/logs/teacher/full_b2535.log
