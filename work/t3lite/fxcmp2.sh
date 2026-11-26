#!/bin/zsh
# 11/16 未明 合成型(什器+物)の先生: 押し直しなし / 45 step ごと / 60 step ごと。印 FXCMP2_DONE
cd ~/dev/PARC2026_pre; L=work/t2eval/.mac_busy; export PYTHONPATH=$HOME/dev/LIBERO-plus PARC_LIBERO=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw
until ( set -o noclobber; echo "fxcmp2 $$" > $L ) 2>/dev/null; do sleep 20; done
for rp in 0 45 60; do echo "== RP $rp"; RP=$rp EPS=2 ./venv/bin/python work/t3lite/fx_cmp.py 2>&1 | grep -a "task\|FXCMP_DONE" | cut -c1-330; done
rm -f $L; echo "$(date +%H:%M) FXCMP2_DONE"
