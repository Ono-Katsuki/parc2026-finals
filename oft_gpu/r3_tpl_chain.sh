#!/bin/bash
# ★ 10/30 夜 今夜の移植の段取り(box)。記録 records/2026-10-30/r3x.md「手本の移植」。
#   setsid nohup bash ~/r3x/r3_tpl_chain.sh >> ~/r3x/tpl_chain.log 2>&1 < /dev/null &
#   (1) gvSS の A(dggv_i0)が済む → 走っている移植(tpl1・tplr)が済む → T の 2 周目(A の終わりの成功を元に・RIS の失敗は別の元で・物体配置は _add_ だけ)
#   (2) B(dggv90_i0、LIBERO-90)が済む → L90 の 1 周目(見た目 → RIS → _add_)。r3t1m の学習と重なるので nice 15・3 並列
#   (3) T の 3 周目(2 周目で失敗した RIS・_add_ を別の元で)
set -uo pipefail
P=$HOME/data/parc; ST=$P/stamps
say() { echo "$(date '+%m/%d %H:%M:%S') $*"; }
tpl_busy() { $HOME/venv_parc/bin/python -c "import subprocess; o=subprocess.run(['ps','-eo','args='],capture_output=True,text=True).stdout; print(sum(1 for l in o.splitlines() if 'r3_transplant.sh' in l and 'r3_tpl_chain' not in l))"; }
say "A(r3dg_dggv_i0)を待つ"
until [ -f $ST/r3dg_dggv_i0 ]; do sleep 60; done
say "A 済み。走っている移植を待つ"
while [ "$(tpl_busy)" != 0 ]; do sleep 60; done
bash ~/r3x/r3_tpl_round.sh 2 T 4 10
say "B(r3dg_dggv90_i0 か R3DG_DONE の 2 回目)を待つ"
until [ -f $ST/r3dg_dggv90_i0 ] || [ "$(grep -c R3DG_DONE $P/r3dg.log)" -ge 2 ]; do sleep 60; done
bash ~/r3x/r3_tpl_round.sh 90a L90 3 15
bash ~/r3x/r3_tpl_round.sh 3 T 3 15
say "TPL_CHAIN_DONE"
