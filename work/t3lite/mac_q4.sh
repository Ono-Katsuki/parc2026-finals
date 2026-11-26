#!/bin/zsh
# ★ 11/04 ユーザーの指示: v4(4B + LoRA + 道具の手、上を通る高さ 15cm)を Mac の u40・cond3 で。T2 r3t2m6 の memG の後に。fla が無いので目安(提出は fla)。
#   ディスク: r3t2m6 の expert の写し(HF)・t3lite の feats.pt(作り直せる)を消して 4B(8.5GB)を入れる
cd ~/dev/PARC2026_pre; R=work/t2eval; O=work/t3lite/q4mac; mkdir -p $O; PY=./venv/bin/python
until [ -f $R/res_r3t2m6c12000/DONE ] && [ ! -f $R/.mac_busy ]; do sleep 60; done
echo "q4mac $$" > $R/.mac_busy
df -h / | tail -1
HF_HUB_DISABLE_PROGRESS_BARS=1 $PY -c "from huggingface_hub import snapshot_download as s; print(s('Qwen/Qwen3.5-4B'))" 2>&1 | tail -1
HF_TOKEN=$(cat ~/.hf_token_models) HF_HUB_DISABLE_PROGRESS_BARS=1 $PY -c "from huggingface_hub import snapshot_download as s; s('HF_MODELS_USER/parc2026-models',repo_type='dataset',allow_patterns='t3lite/ft4_q4b/*',local_dir='$O/dl')" 2>&1 | tail -1
export PYTHONPATH=$HOME/dev/LIBERO-plus:$PWD PARC_LIBERO=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw PYTHONUNBUFFERED=1
caffeinate -i $PY oft_gpu/pod1103/qwen_tool.py --adapter $O/dl/t3lite/ft4_q4b --ver 4 --port 8735 --hover 0.15 --instr-fix work/evalcfg/r3_instr_fix.json > $O/srv.log 2>&1 &
SP=$!
for i in $(seq 1 120); do curl -s -o /dev/null http://127.0.0.1:8735/health && break; grep -q Traceback $O/srv.log && break; sleep 5; done
curl -s -o /dev/null http://127.0.0.1:8735/health || { echo "★ サーバ"; tail -4 $O/srv.log | cut -c1-160; kill $SP; rm -f $R/.mac_busy; exit 1; }
caffeinate -i $PY work/eval_t3_policy.py --meta work/t3_train/BENCH.json --server-url http://127.0.0.1:8735 --max-steps 300 --limit 0 --bddl-dir work/t3_u55 --episodes 2 --init-dir work/t3_u55_init --out $O/u40.json > $O/eval_u40.log 2>&1
caffeinate -i $PY work/eval_t3_policy.py --meta work/t3_train/BENCH.json --server-url http://127.0.0.1:8735 --max-steps 300 --limit 0 --bddl-dir work/t3_cond3 --episodes 1 --cond-hard --cond-seed 951 --init-dir work/t3_cond3_init --out $O/cond3.json > $O/eval_cond3.log 2>&1
kill $SP; rm -f $R/.mac_busy
$PY - <<'PY'
import json
nd = {l.strip() for l in open("work/evalcfg/t3_u40_nodemo.txt") if l.strip()}
def line(nm, r):
    ee = sorted(x.get("ee_to_obj_min", 9) for x in r)
    print(f"RESULT {nm}: 成功 {sum(1 for x in r if x.get('done') and not x.get('collided'))}/{len(r)}・持ち上げ {sum(1 for x in r if (x.get('obj_lift_max') or 0) >= .03)}・最接近 {ee[len(ee)//2]*100:.1f}cm・衝突 {sum(1 for x in r if x.get('collided'))}")
u = json.load(open("work/t3lite/q4mac/u40.json")); line("u40", u); line("u40手本0", [x for x in u if any(k in x["task"] for k in nd)]); line("cond3", json.load(open("work/t3lite/q4mac/cond3.json")))
PY
echo Q4MAC_DONE
