#!/bin/zsh
# 11/15 通しの再現性: 同じ 1 課題(KS9 turn on the stove、5 回中 3 回失敗)を既定の設定で 3 回、行動列を記録して最初に分かれる step を探す
cd ~/dev/PARC2026_pre || exit 1; L=work/t2eval/.mac_busy; S=work/t3lite
until ( set -o noclobber; echo "e2eqdet $$" > $L ) 2>/dev/null; do sleep 20; done
export PYTHONPATH=$HOME/dev/LIBERO-plus PARC_LIBERO=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw MAGICK_HOME=/opt/homebrew OMP_NUM_THREADS=2 PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1
for r in 1 2 3; do
  pt=$((8810+r)); rm -f $S/fxh/det${r}_trace.jsonl
  cd work/t3sub_g; env -i HOME=$HOME PATH=/usr/bin:/bin ../../venv/bin/python policy_server.py --port $pt > $HOME/dev/PARC2026_pre/$S/fxh/det$r.srv 2>&1 < /dev/null & SP=$!; cd ~/dev/PARC2026_pre
  for t in $(seq 60); do curl -sf -m 2 http://127.0.0.1:$pt/health > /dev/null 2>&1 && break; sleep 10; done
  env PARC_T3_TRACE=$S/fxh/det${r}_trace.jsonl ./venv/bin/python work/eval_t3_policy.py --server-url http://127.0.0.1:$pt --bddl-dir work/t3sub/ks9on --init-dir work/t3_fx_init --meta work/t3_train/BENCH.json --limit 0 --episodes 2 --max-steps 300 --out $S/fxh/det$r.json > $S/fxh/det$r.log 2>&1 < /dev/null
  kill $SP 2>/dev/null; sleep 15
done
rm -f $L; echo "$(date +%H:%M) DET_DONE"
