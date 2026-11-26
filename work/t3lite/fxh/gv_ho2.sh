#!/bin/zsh
# ★ 11/22 机上の物差しの絵を足す: 取り置き gt_view_ho は回転ありが 36 枚だけ → 新しい種(GVSEED=ho1122)で視点つきの絵を作る(init 1・視点 5・見た目 2)。学習には入れない。印 GV_HO2_DONE
cd ~/dev/PARC2026_pre || exit 1; L=$HOME/dev/PARC2026_pre/work/t2eval/.mac_busy
until ( set -o noclobber; echo "gv_ho2 $$" > $L ) 2>/dev/null; do sleep 20; done; trap "rm -f $L" EXIT
export PYTHONPATH=$HOME/dev/LIBERO-plus PARC_LIBERO=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw GVSEED=ho1122 NVIS=2 GV_ZMIN=0.3
./venv/bin/python work/t3lite/gt_view.py work/t3lite/gt_view_ho2 0/1 1 5 > work/t3lite/fxh/gv_ho2.log 2>&1
echo "$(date +%H:%M) GV_HO2_DONE $(ls work/t3lite/gt_view_ho2 | wc -l)" >> work/t3lite/fxh/gv_ho2.log
