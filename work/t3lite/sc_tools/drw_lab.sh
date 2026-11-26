#!/bin/zsh
# 学習用の配置(work/t3_drw_init_tr・課題ごと 16)で、方策なしの縁つまみを 側 × 寄せ(× 直角のずらし)で試し、状態ごとの「通る側」をラベルにする元を作る
cd ~/dev/PARC2026_pre || exit 1
SC=/tmp/scratchpad
export PYTHONPATH=$HOME/dev/LIBERO-plus PARC_LIBERO=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw DRW_INIT=work/t3_drw_init_tr
until grep -q C7DRW_ALL_DONE $SC/c7drw.out; do /bin/sleep 20; done
O=work/t3lite/fxh/drw_lab; mkdir -p $O
S1=KITCHEN_SCENE1_open_the_top_drawer_of_the_cabinet_and_put_the_bowl_in_it; S5=KITCHEN_SCENE5_put_the_black_bowl_in_the_top_drawer_of_the_cabinet
S4=KITCHEN_SCENE4_put_the_black_bowl_in_the_bottom_drawer_of_the_cabinet; S10=KITCHEN_SCENE10_put_the_black_bowl_in_the_top_drawer_of_the_cabinet
(
for p in -2 -3 -4 -1; do
  [ -f $O/A_${S4}__p$p.out ] && grep -q DRW_SWEEP_DONE $O/A_${S4}__p$p.out && continue
  DRW_PERP=$p ./venv/bin/python work/t3lite/fxh/drw_sweep.py A_$S4 90 2.6,3.2,3.9 16 > $O/A_${S4}__p$p.out 2>&1
done; echo S4_DONE
) &
for t in A_$S1 A_$S5 A_$S10 C_$S1 E_$S1 E_$S5; do
  [ -f $O/${t}__p0.out ] && grep -q DRW_SWEEP_DONE $O/${t}__p0.out && continue
  ./venv/bin/python work/t3lite/fxh/drw_sweep.py $t 90 2.6,3.2,3.9 16 > $O/${t}__p0.out 2>&1
done
wait
echo DRW_LAB_ALL_DONE
