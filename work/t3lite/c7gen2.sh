#!/bin/zsh
# ★ 11/20 04:32 c7gen.sh の続き: c7_all(Qwen の全重ねの学習用)を 3 シャードで(1 本だと 3 時間 → 1 時間)。課題ごとの .ok で途中から続けられる。
#   c7_ho は c7gen.sh の子(pid 46924)がそのまま作り続けている。c7_all が済んだら c7_arm(視点の網の保険・優先は低い)を 2 シャードで。印 C7GEN2_DONE
cd ~/dev/PARC2026_pre || exit 1; S=work/t3lite; export PYTHONPATH=$HOME/dev/LIBERO-plus PARC_LIBERO=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw PYTHONUNBUFFERED=1
P=work/t3_pool_init_synth,work/t3_pool_init,work/t3_u55_train_init,work/t3_gtr_init_z
Q=(); for k in 0 1 2; do VIS_ONLY="" C7_HOME=1 nice ./venv/bin/python $S/cam_gen7.py $S/c7_all $k/3 $P 16 4 7 > $S/c7_all_$k.log 2>&1 < /dev/null & Q+=($!); done; for p in $Q; do wait $p; done
echo "$(date +%H:%M) c7_all $(ls $S/c7_all | grep -c npz) 枚・課題 $(ls $S/c7_all | grep -c '\.ok')・印 $(grep -ac CAMGEN7_DONE $S/c7_all_?.log | tr '\n' ' ')"
Q=(); for k in 0 1; do VIS_ONLY="" nice ./venv/bin/python $S/cam_gen7.py $S/c7_arm $k/2 work/t3_pool_init_synth,work/t3_u55_train_init 6 3 8 > $S/c7_arm_$k.log 2>&1 < /dev/null & Q+=($!); done; for p in $Q; do wait $p; done
echo "$(date +%H:%M) c7_arm $(ls $S/c7_arm | grep -c npz) 枚"; echo "$(date +%H:%M) C7GEN2_DONE"
