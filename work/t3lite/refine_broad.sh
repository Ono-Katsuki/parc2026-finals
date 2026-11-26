#!/bin/zsh
# ★ 11/07 補正器のデータを広げる: LIBERO の別課題 240(u55 と同名なし)+ 78 課題のわざと外す試行。sim だけ(MPS を使わない)。
cd ~/dev/PARC2026_pre; D=work/t3lite/refd
export PYTHONPATH=$HOME/dev/LIBERO-plus PARC_LIBERO=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw MAGICK_HOME=/opt/homebrew PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1
for k in 0 1 2 3 4 5; do caffeinate -i ./venv/bin/python work/t3lite/refine_collect.py --tasks work/t3lite/broad_bddl --out $D/b1 --eps 3 --seed 11 --miss .3 --shard $k/6 > $D/b1_$k.log 2>&1 & done; wait
for k in 0 1 2 3 4 5; do caffeinate -i ./venv/bin/python work/t3lite/refine_collect.py --out $D/m1 --eps 3 --seed 12 --miss .6 --shard $k/6 > $D/m1_$k.log 2>&1 & done; wait
du -sh $D/b1 $D/m1; ls $D/b1 | wc -l; ls $D/m1 | wc -l; echo REFINE_BROAD_DONE
