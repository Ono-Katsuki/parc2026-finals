#!/bin/bash
# ★ 11/20 13:40 Pod: 視点の網 cam_net7(全重ねの画 c7_all + c7y_tr を足して学習し直し)→ c7_ho・c7y_ho の物差しで元の cam_net6 と比べる。印 CAM7_DONE
mkdir -p /root/cam7/work && cd /root/cam7 || exit 1; ln -sfn /workspace/p7/camx work/t3lite
export PYTHONPATH=/root/sim/LIBERO-plus PARC_LIBERO=/root/sim/LIBERO-plus PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 NP=16; PY=/root/simenv/bin/python
C7=/workspace/p7/c7_all,/root/sim/pre/work/t3lite/c7y_tr $PY work/t3lite/cam_net7.py work/t3lite/cam_net7.pt 30 2>&1 | grep -v Warning
for d in /workspace/p7/c7_ho /root/sim/pre/work/t3lite/c7y_ho; do for c in cam_net6 cam_net7; do echo "== $c $d"; $PY work/t3lite/cam_dir.py $d work/t3lite/$c.pt x 2>&1 | grep -v Warning; done; done
echo CAM7_DONE
