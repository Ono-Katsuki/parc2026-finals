#!/bin/zsh
# 下段の引き出し(SCENE4)の椀: 手首の向き(+90 / −90)と、戸棚から離す向きのずらし(perp)を 2 状態で比べる(方策なし)
cd /Users/USER/dev/PARC2026_pre
T=A_KITCHEN_SCENE4_put_the_black_bowl_in_the_bottom_drawer_of_the_cabinet
for yw in -90 90; do for pp in 0 -2; do
  DRW_PERP=$pp DRW_INIT=work/t3_u55_init_h PYTHONPATH=$HOME/dev/LIBERO-plus PARC_LIBERO=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw ./venv/bin/python work/t3lite/fxh/drw_sweep.py $T $yw 2.6,3.9 2 2>&1 | grep -a "#\|d [0-9]" | cut -c1-300 | sed "s/^/yaw $yw perp $pp /"
done; done
echo S4B_DONE
