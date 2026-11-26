#!/bin/zsh
# ★ 11/18 照明の変種を部屋ごとに全部なめた視点データ camd3(CPU・1 本だけ・空き 2.5GB 未満で待つ)。印 CAMD3_DONE
cd ~/dev/PARC2026_pre
CAMLIGHT=1 NVIS=6 CAMSEED=L3 CAMGEN_TMP=/tmp/t3camgen3 PYTHONPATH=$HOME/dev/LIBERO-plus PARC_LIBERO=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw PYTHONUNBUFFERED=1 nice -n 10 ./venv/bin/python work/t3lite/cam_gen.py work/t3lite/camd3 0/1 20 > work/t3lite/camd3.out 2>&1
echo "$(date +%H:%M) CAMD3_DONE $(ls work/t3lite/camd3 | wc -l)" >> work/t3lite/camd3.out
