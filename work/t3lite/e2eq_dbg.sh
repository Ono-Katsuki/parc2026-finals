#!/bin/zsh
cd ~/dev/PARC2026_pre || exit 1; L=work/t2eval/.mac_busy; S=work/t3lite; F=$HOME/dev/PARC2026_final/compe/t3/assets
until ( set -o noclobber; echo "e2eqd $$" > $L ) 2>/dev/null; do sleep 20; done; trap "rm -f $L" EXIT
export PYTHONPATH=$HOME/dev/LIBERO-plus PARC_LIBERO=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw MAGICK_HOME=/opt/homebrew OMP_NUM_THREADS=2 PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1
cd work/t3sub_g; env -i HOME=$HOME PATH=/usr/bin:/bin T3_DBG=$HOME/dev/PARC2026_pre/$S/fxh/dbg_soup.txt ../../venv/bin/python policy_server.py --port 8792 > $HOME/dev/PARC2026_pre/$S/fxh/dbg_soup.srv 2>&1 < /dev/null & SP=$!; cd ~/dev/PARC2026_pre
trap "kill $SP 2>/dev/null; rm -f $L" EXIT
for t in $(seq 60); do curl -sf -m 2 http://127.0.0.1:8792/health > /dev/null 2>&1 && break; sleep 10; done
env PARC_T3_TRACE=$S/fxh/dbg_soup_trace.jsonl ./venv/bin/python work/eval_t3_policy.py --server-url http://127.0.0.1:8792 --bddl-dir work/t3sub/soup1 --init-dir $F/init_files/libero_t3 --limit 0 --episodes 1 --max-steps 300 --out $S/fxh/dbg_soup.json > $S/fxh/dbg_soup.log 2>&1 < /dev/null
echo "$(date +%H:%M) DBG_DONE"
