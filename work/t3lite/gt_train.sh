#!/bin/zsh
# ★ 11/04 位置当ての学習用の正解付きの例(ユーザーの指示): t3_train のうち u55 と重ならない 78 課題 × 8 回(bddl の乱数の配置)
cd ~/dev/PARC2026_pre
S=$1
./venv/bin/python $S/dump_srv.py $S/live_tmp2.png > $S/dump_tr.log 2>&1 &
SP=$!; sleep 4
PARC_T3_GT_DUMP=work/t3lite/gt_train PYTHONPATH=$HOME/dev/LIBERO-plus PARC_LIBERO=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw ./venv/bin/python work/eval_t3_policy.py \
  --meta work/t3_train/BENCH.json --server-url http://127.0.0.1:8690 --max-steps 1 --limit 0 --bddl-dir work/t3lite/gtr_bddl --episodes 8 --out $S/gtr.json > $S/gtr_eval.log 2>&1
kill $SP; echo GT_TRAIN_DONE $(ls work/t3lite/gt_train | wc -l)
