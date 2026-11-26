#!/bin/zsh
# ★ 11/16 夜 摂動つきの例の 2 巡目(視点を 1 init あたり 12 に増やす・乱数は別)。根拠: 置く点は見える物の上(皿・椀)なら 0.4〜1.1cm、見えない領域(机の上の元の位置)は 4〜20cm = 場面ごとの画素を覚えていて視点が動くと外れる → 視点の数を増やす
#   出力 work/t3lite/gt_view2、印 GTVIEW2_DONE
cd ~/dev/PARC2026_pre || exit 1; S=work/t3lite; L=work/t2eval/.mac_busy
export PYTHONPATH=$HOME/dev/LIBERO-plus PARC_LIBERO=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw PYTHONUNBUFFERED=1
until ( set -o noclobber; echo "gtview2 $$" > $L ) 2>/dev/null; do sleep 20; done; trap "rm -f $L" EXIT
P=(); for k in 0 1 2; do GVSEED=b CAMGEN_TMP=/tmp/t3gtview2_$k ./venv/bin/python $S/gt_view.py $S/gt_view2 $k/3 3 12 > $S/gt_view2_$k.log 2>&1 < /dev/null & P+=($!); done; for p in $P; do wait $p; done
echo "$(date +%H:%M) $(grep -ah GTVIEW_DONE $S/gt_view2_?.log | tr '\n' ' ') 枚数 $(ls $S/gt_view2 | grep -c npz)"; echo GTVIEW2_DONE
