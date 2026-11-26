#!/bin/zsh
# ★ 11/18 23:15 全重ねで視点の網が外れた 17/60 は成功 0(合った 43 回は成功 18)。外れは居間 × 大きい回転。当て布ありで照明の変種の視点データを撮り直し(camd4、別の種)→ 黒い画を捨てて学習し直す cam_net6。印 CAMNET6_DONE
cd ~/dev/PARC2026_pre || exit 1; S=work/t3lite; L=work/t2eval/.mac_busy
until grep -q R6_DONE $S/resume_1118f.out 2>/dev/null; do sleep 30; done
until ( set -o noclobber; echo "camd4 $$" > $L ) 2>/dev/null; do sleep 20; done; trap "rm -f $L" EXIT
CAMLIGHT=1 NVIS=6 CAMSEED=L4 CAMGEN_TMP=/tmp/t3camgen4 PYTHONPATH=$HOME/dev/LIBERO-plus PARC_LIBERO=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw PYTHONUNBUFFERED=1 ./venv/bin/python $S/cam_gen.py $S/camd4 0/1 20 > $S/camd4.out 2>&1
echo "$(date +%H:%M) CAMD4_DONE $(ls $S/camd4 | wc -l)" >> $S/camd4.out
[ $(ls $S/camd4 | wc -l) -ge 500 ] || { echo "★ camd4 が少ない" >> $S/camd4.out; exit 1; }
PYTHONPATH=$HOME/dev/LIBERO-plus PARC_LIBERO=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw MAGICK_HOME=/opt/homebrew PYTORCH_ENABLE_MPS_FALLBACK=1 PYTHONUNBUFFERED=1 ./venv/bin/python $S/cam_net6.py $S/cam_net6.pt 30 > $S/cam_net6.out 2>&1
