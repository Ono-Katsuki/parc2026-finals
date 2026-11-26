#!/bin/zsh
# π フルパラ(box 10/02、r1mix 配合、step 993 / 500)とベース v044 を t2 で Mac 評価(ユーザーの指示)。
#   nohup zsh work/pi_full_mac_eval.sh > work/logs/pi_full_mac_eval.log 2>&1 &
#   ノブ: PI_EVALS="base step993 step500"(この順に測る) SETS="t2"
#   物差しは box と同じ t2 40 タスク × 4 ep(seed 200〜)。サーバは finals_pi/policy_server.py の写し。配線は既定のまま(env を渡さない = 採点と同じ)
#   checkpoint は HF HF_MODELS_USER/parc2026-models の pi/r1mix/<step名>(box の pi_export.sh が上げる)。上がるまで待って取る
set -uo pipefail; setopt nullglob
cd ~/dev/PARC2026_pre
say() { echo "$(date '+%m/%d %H:%M') $*"; }
KIT=$HOME/dev/PARC2026_pre; LP=$HOME/dev/LIBERO-plus; PORT=8470; ROOT=work/pi_full_eval; CK=work/pi_full_ckpt
mkdir -p $ROOT $CK work/logs work/t1csv
export MUJOCO_GL=glfw PYTHONPATH="$LP:$KIT" PARC_LIBERO="$LP" MPLBACKEND=Agg PYTHONUNBUFFERED=1
fetch() {  # fetch <step名>: HF の pi/r1mix/<step名> を $CK/<step名> へ(最大 4h 待つ)
  local s=$1 i
  [ -f $CK/$s/model.safetensors ] && return 0
  say "[$s] HF に上がるのを待って取得"
  for i in $(seq 1 240); do
    HF_TOKEN=$(cat ~/.hf_token_models) python3 - $s $CK <<'PY' && return 0
import os, sys
from huggingface_hub import HfApi, snapshot_download
s, ck = sys.argv[1], sys.argv[2]
files = [f for f in HfApi().list_repo_files("HF_MODELS_USER/parc2026-models", repo_type="dataset") if f.startswith(f"pi/r1mix/{s}/")]
if not any(f.endswith("/model.safetensors") for f in files):
    sys.exit(1)
snapshot_download("HF_MODELS_USER/parc2026-models", repo_type="dataset", allow_patterns=[f"pi/r1mix/{s}/*"], local_dir=f"{ck}/_dl")
os.replace(f"{ck}/_dl/pi/r1mix/{s}", f"{ck}/{s}")
print("  取得", s, sorted(os.listdir(f"{ck}/{s}")))
PY
    sleep 60
  done
  return 1
}
srv_dir() {  # srv_dir <名前> <policy dir>: サーバの置き場(policy_server.py は写し、vendor と hf_cache は symlink)
  local d=$ROOT/srv_$1
  rm -rf $d; mkdir -p $d/model_weights
  cp finals_pi/policy_server.py $d/; ln -s $KIT/finals_pi/vendor $d/vendor
  ln -s $2 $d/model_weights/policy; ln -s $KIT/finals_pi/model_weights/hf_cache $d/model_weights/hf_cache
  echo $d
}
for name in ${=PI_EVALS:-base step993 step500}; do
  case $name in
    base) pol=$KIT/finals_pi/model_weights/policy;;
    *) fetch $name || { say "★ [$name] HF から取れない"; continue; }; pol=$KIT/$CK/$name;;
  esac
  for set in ${=SETS:-t2}; do
    case $set in t2) tf=t2_tasks.txt; nt=40;; t1r) tf=t1_ruler_tasks.txt; nt=90;; esac
    tag=${name}_$set; out=$ROOT/eval_$tag
    [ -f $out/DONE ] && { say "[$tag] 済み"; continue; }
    say "== [$tag] 開始($tf × 4 ep、seed 200)"
    d=$(srv_dir $name $pol)
    ./venv/bin/python $d/policy_server.py --port $PORT > work/logs/srv_pifull_$tag.log 2>&1 &
    S=$!
    for n in $(seq 1 120); do curl -s -o /dev/null http://127.0.0.1:$PORT/health && break; grep -q Traceback work/logs/srv_pifull_$tag.log && break; sleep 5; done
    curl -s -o /dev/null http://127.0.0.1:$PORT/health || { say "★ [$tag] サーバ起動失敗"; tail -5 work/logs/srv_pifull_$tag.log; kill $S 2>/dev/null; continue; }
    mkdir -p $out; t0=$(date +%s)
    env PARC_POLICY_URL=http://127.0.0.1:$PORT PARC_POLICY_PROTO=official PARC_EVAL=1 PARC_SEED0=200 \
        PARC_TC=work/evalcfg/tc.json PARC_TASKS=work/evalcfg/$tf PARC_OUT=$out PARC_MODEL_PATH=$pol \
        PARC_T1_TASKS_CSV=work/t1csv/pifull_$tag.csv ./venv/bin/python work/collect_dpo.py 4 $nt > work/logs/eval_pifull_$tag.log 2>&1
    rc=$?; kill $S 2>/dev/null; wait $S 2>/dev/null; sleep 5
    n=$(ls $out/*.npz 2>/dev/null | wc -l | tr -d ' ')
    if [ $rc -eq 0 ] && [ $n -ge $(( nt * 95 / 100 )) ]; then
      touch $out/DONE
      ./venv/bin/python - $out <<'PY'
import glob, json, sys, collections, numpy as np
ok = n = col = 0; jerk = []; cat = collections.defaultdict(lambda: [0, 0])
for f in glob.glob(sys.argv[1] + "/*.npz"):
    m = json.loads(str(np.load(f, allow_pickle=True)["meta"]))
    for e in m["episodes"]:
        s = bool(e.get("success")) and not e.get("collided"); n += 1; ok += s; col += bool(e.get("collided"))
        c = cat[m.get("category", "?")]; c[0] += s; c[1] += 1
        if s: jerk.append(e.get("jerk", 0))
print(f"  → 成功 {ok}/{n} = {100*ok/max(n,1):.1f}%  衝突 {col}  jerk中央 {np.median(jerk) if jerk else 0:.0f}  | " + "  ".join(f"{k[:10]} {v[0]}/{v[1]}" for k, v in sorted(cat.items())))
PY
      say "[$tag] 完了 $(( ($(date +%s) - t0) / 60 )) 分"
    else
      say "★ [$tag] 欠け(rc=$rc npz=$n / $nt)"; tail -5 work/logs/eval_pifull_$tag.log
    fi
  done
done
say "PI_FULL_MAC_EVAL_DONE"
