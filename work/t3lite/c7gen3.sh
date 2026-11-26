#!/bin/zsh
# ★ 11/23 14:20 c7_all2: Qwen の全重ねの学習用の画を別の種(8)で撮り足す(c7gen2.sh と同じ作り・課題ごと 環境 12 × 配置 4・init は学習側の置き場だけ = 物差しの init は使わない)。印 C7GEN3_DONE
cd ~/dev/PARC2026_pre || exit 1; S=work/t3lite; export PYTHONPATH=$HOME/dev/LIBERO-plus PARC_LIBERO=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw PYTHONUNBUFFERED=1
L=work/t2eval/.mac_busy; ( set -o noclobber; echo "c7gen3 $$" > $L ) 2>/dev/null || { echo "★ ロックあり $(cat $L)"; exit 1; }; trap "rm -f $L" EXIT
P=work/t3_pool_init_synth,work/t3_pool_init,work/t3_u55_train_init,work/t3_gtr_init_z
Q=(); for k in 0 1 2; do VIS_ONLY="" C7_HOME=1 CAMGEN_TMP=/tmp/t3c7all2_$k nice ./venv/bin/python $S/cam_gen7.py $S/c7_all2 $k/3 $P 12 4 8 > $S/c7_all2_$k.log 2>&1 < /dev/null & Q+=($!); done; for p in $Q; do wait $p; done
echo "$(date +%H:%M) c7_all2 $(ls $S/c7_all2 | grep -c npz) 枚・課題 $(ls $S/c7_all2 | grep -c '\.ok')・印 $(grep -ac CAMGEN7_DONE $S/c7_all2_?.log | tr '\n' ' ')"; echo "$(date +%H:%M) C7GEN3_DONE"
