#!/bin/zsh
# 置き場が物の課題の、初期状態での置き場の位置を全組ぶん書き出す(測定専用・シム 1 本ずつ・ロックは取らない)
cd /Users/USER/dev/PARC2026_pre || exit 1; F=$HOME/dev/PARC2026_final/compe/t3/assets/init_files/libero_t3; O=work/t3lite/fxh
export PYTHONPATH=$HOME/dev/LIBERO-plus PARC_LIBERO=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw OMP_NUM_THREADS=2 PYTHONUNBUFFERED=1
./venv/bin/python work/t3lite/sc_tools/dest_pos.py work/t3sub/drw_0 work/t3_drw_init_h 4 $O/dest_d951_0.json
./venv/bin/python work/t3lite/sc_tools/dest_pos.py work/t3sub/cs_0 work/t3_gtr_init_h 2 $O/dest_c951_0.json
./venv/bin/python work/t3lite/sc_tools/dest_pos.py work/t3sub/cs_1 work/t3_gtr_init_h 2 $O/dest_c951_1.json
./venv/bin/python work/t3lite/sc_tools/dest_pos.py work/t3sub/g17_u40_0 work/t3_u55_init_h 2 $O/dest_u951_0.json
./venv/bin/python work/t3lite/sc_tools/dest_pos.py work/t3sub/g17_u40_1 work/t3_u55_init_h 2 $O/dest_u951_1.json
./venv/bin/python work/t3lite/sc_tools/dest_pos.py work/t3sub/offb_0 $F 10 $O/dest_off951_0.json
./venv/bin/python work/t3lite/sc_tools/dest_pos.py work/t3sub/offb_1 $F 10 $O/dest_off951_1.json
echo DEST_ALL_DONE
