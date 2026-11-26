#!/bin/zsh
# 11/22 引き出しの中の椀の絵(全重ね)を撮る: 学習用(新しい配置)→ 確かめ用(物差しの配置・別の種)
cd ~/dev/PARC2026_pre || exit 1
export PYTHONPATH=$HOME/dev/LIBERO-plus PARC_LIBERO=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw C7_HOME=1
./venv/bin/python work/t3lite/cam_gen7.py work/t3lite/c7_drw 0/1 work/t3_drw_init_tr 10 8 7 || exit 1
./venv/bin/python work/t3lite/cam_gen7.py work/t3lite/c7_drw_ho 0/1 work/t3_drw_init_h 4 6 11 || exit 1
C7_FILTER='^A_KITCHEN_SCENE4_put_the_black_bowl_in_the_bottom_drawer_of_the_cabinet$' ./venv/bin/python work/t3lite/cam_gen7.py work/t3lite/c7_drw_ho 0/1 work/t3_u55_init_h 4 6 11 || exit 1
echo C7DRW_ALL_DONE
