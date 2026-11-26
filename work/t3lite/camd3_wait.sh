#!/bin/zsh
# ★ 11/18 camd3 の生成を通し比較(P_DONE)の後に再開(13:39 空き 1.7GB で止めた。作成済みは飛ばす)
cd ~/dev/PARC2026_pre; until grep -q P_DONE work/t3lite/e2eq_p.out 2>/dev/null; do sleep 30; done
exec work/t3lite/camd3.sh
