#!/bin/zsh
# ★ 11/06 T2 候補 r3t2m4 41k(T3 の学習なし・課題 5,380 を覚えた π)を T3 の物差し u40・cond3 で(Mac)。T2 の学習済み π は T3 の LB に出したことがない。
#   平均化なし(PARC_TE=0)= pi90k の u40 と同じ条件。サーバは提出の版を env なしに近い形で。LB には出さない。
set -uo pipefail
cd ~/dev/PARC2026_pre; KIT=$PWD; L=work/t3lite; D=$L/t2m4; PY=./venv/bin/python; PORT=8477
export PYTHONPATH=$HOME/dev/LIBERO-plus PARC_LIBERO=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw MAGICK_HOME=/opt/homebrew PYTHONUNBUFFERED=1
say() { echo "$(date -u '+%m/%d %H:%M:%S') mac_t2_u40: $*"; }
S=$D/srv; rm -rf $S; mkdir -p $S/model_weights
cp work/t2eval/pte/srv_sub/policy_server.py $S/; ln -s $KIT/finals_pi/vendor $S/vendor; ln -s $KIT/work/t2eval/pte/policy $S/model_weights/policy; ln -s $KIT/finals_pi/model_weights/hf_cache $S/model_weights/hf_cache
( cd $S && exec env -i HOME=$HOME PATH=/usr/bin:/bin:/usr/sbin:/sbin PARC_TE=0 $KIT/venv/bin/python policy_server.py --port $PORT ) > $D/srv.log 2>&1 &
SP=$!
for i in $(seq 1 120); do curl -s -o /dev/null http://127.0.0.1:$PORT/health && break; grep -q Traceback $D/srv.log && break; sleep 5; done
curl -s -o /dev/null http://127.0.0.1:$PORT/health || { say "★ サーバが起動しない"; tail -5 $D/srv.log; kill $SP 2>/dev/null; exit 1; }
say "u40"; caffeinate -i $PY work/eval_t3_policy.py --meta work/t3_train/BENCH.json --server-url http://127.0.0.1:$PORT --max-steps 300 --limit 0 --bddl-dir work/t3_u55 --episodes 2 --init-dir work/t3_u55_init --out $D/u40.json > $D/eval_u40.log 2>&1
say "U40_DONE rc=$?"
kill $SP 2>/dev/null; wait $SP 2>/dev/null
say "T2U40_DONE"
