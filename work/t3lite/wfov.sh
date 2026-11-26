#!/bin/zsh
# ★ 11/19 開始姿勢の手首カメラの視野の測定(sim だけ・3 並走)。動画つき評価(VID_DONE)のあと。印 WFOV_ALL_DONE
cd ~/dev/PARC2026_pre || exit 1; S=work/t3lite
until grep -q VID_DONE $S/vid.out 2>/dev/null; do sleep 20; done
P=(); for k in 0 1 2; do env PYTHONPATH=$HOME/dev/LIBERO-plus PARC_LIBERO=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw ./venv/bin/python $S/wrist_fov.py $S/wfov_$k.json $k/3 > $S/wfov_$k.log 2>&1 < /dev/null & P+=($!); done; for p in $P; do wait $p; done
echo "$(date +%H:%M) WFOV_ALL_DONE $(grep -h WFOV_DONE $S/wfov_?.log | tr '\n' ' ')"
