#!/bin/zsh
# 10/29 r3pa の暗記の判定を Mac で(ユーザーの指示)。records/2026-10-29/r3_memorization_mac.md
#   JOBS="base:S r3pa60k:S r3pa60k:F base:F" の順に 1 本ずつ(Mac の RAM は π サーバ 1 本 + 格子チェーンで埋まる)。
#   S = 学習した課題 × init 0〜3(採点の init と同じ番号、seed 200〜203 = 学習の seed 42〜 とは別)
#   F = 学習した課題 × init 40〜43(どのプールも集めていない init、Objects Layout は init が 1 つなので除く)
#   重みは 1 つずつ置く(空き 21GB): 次のジョブで使わないモデルは消す(モデルは HF から取り直せる。削除の規律の「モデルは消して良い」)。
#   起動: nohup zsh work/r3_seen/eval_seen_mac.sh > work/logs/r3_seen_eval.log 2>&1 &
set -uo pipefail; setopt nullglob
cd ~/dev/PARC2026_pre
LOCK=work/r3_seen/eval.lock
mkdir $LOCK 2>/dev/null || { echo "既に動いている($LOCK)→ 重ねない"; exit 1; }
trap 'rmdir $LOCK' EXIT
say() { echo "$(date '+%m/%d %H:%M') $*"; }
KIT=$HOME/dev/PARC2026_pre; LP=$HOME/dev/LIBERO-plus; PORT=${PORT:-8481}; R=work/r3_seen; M=$R/models
mkdir -p $R/eval work/t1csv
export MUJOCO_GL=glfw PYTHONPATH="$LP:$KIT" PARC_LIBERO="$LP" MPLBACKEND=Agg PYTHONUNBUFFERED=1
JOBS=(${=JOBS:-base:S r3pa60k:S r3pa60k:F base:F})
fetch() {  # fetch <モデル名>
  local nm=$1
  [ -f $M/$nm/model.safetensors ] && return 0
  say "[$nm] 取得"
  case $nm in
    base) mkdir -p $M/base; cp $R/base_cfg/* $M/base/   # config・前後処理は box の同梱物(pi_box_kit.tar.zst)、重みは公開 v044(r3_pi.sh と同じ)
      ./venv/bin/python - <<'PY' || return 1
import os, shutil
from huggingface_hub import hf_hub_download
d = "work/r3_seen/models"
f = hf_hub_download("lerobot/pi05_libero_finetuned_v044", "model.safetensors", local_dir=d + "/_dl_v044")
shutil.move(f, d + "/base/model.safetensors"); shutil.rmtree(d + "/_dl_v044", ignore_errors=True)
PY
      ;;
    r3pa*) local step=${nm#r3pa}; step=${step%k}000
      HF_TOKEN=$(cat ~/.hf_token_models) ./venv/bin/python - $step $M/$nm <<'PY' || return 1
import os, sys, shutil
from huggingface_hub import snapshot_download
step, dst = sys.argv[1], sys.argv[2]
p = f"pi/r3/r3pa/ckpt_{step}"
snapshot_download("HF_MODELS_USER/parc2026-models", repo_type="dataset", allow_patterns=[p + "/*"], local_dir=dst + "_dl", max_workers=8)
os.replace(os.path.join(dst + "_dl", p), dst); shutil.rmtree(dst + "_dl", ignore_errors=True)
print("  取得", sorted(os.listdir(dst)))
PY
      ;;
  esac
  [ -f $M/$nm/model.safetensors ]
}
for ((j = 1; j <= ${#JOBS}; j++)); do
  nm=${JOBS[$j]%%:*}; set=${JOBS[$j]#*:}
  case $set in S) io=0; tf=$R/seen_r3pa_S.txt;; F) io=40; tf=$R/seen_r3pa_F.txt;; esac
  tag=${nm}_$set; out=$R/eval/$tag; nt=$(grep -c . $tf)
  if [ -f $out/DONE ]; then say "[$tag] 済み"; else
    # 空きが 12GB 未満なら、このジョブで使わないモデルを先に消す
    for o in $M/*(/); do [ ${o:t} = $nm ] || [ ${o:t} = _dl_v044 ] && continue
      [ $(df -g ~ | awk 'NR==2{print $4}') -lt 12 ] && { say "空き不足 → ${o:t} を消す(HF から取り直せる)"; rm -rf $o; }; done
    fetch $nm || { say "★ [$nm] 取得失敗"; continue; }
    d=$R/srv_$nm; rm -rf $d; mkdir -p $d/model_weights
    cp finals_pi/policy_server.py $d/; ln -s $KIT/finals_pi/vendor $d/vendor
    ln -s $KIT/$M/$nm $d/model_weights/policy; ln -s $KIT/finals_pi/model_weights/hf_cache $d/model_weights/hf_cache
    say "== [$tag] 開始($nt 課題 × 4 ep、init $io〜、seed 200〜)"
    ./venv/bin/python $d/policy_server.py --port $PORT > work/logs/srv_r3seen_$tag.log 2>&1 &   # ★ 採点と同じく env なし
    S=$!
    for n in $(seq 1 120); do curl -s -o /dev/null http://127.0.0.1:$PORT/health && break; grep -q Traceback work/logs/srv_r3seen_$tag.log && break; sleep 5; done
    curl -s -o /dev/null http://127.0.0.1:$PORT/health || { say "★ [$tag] サーバ起動失敗"; tail -5 work/logs/srv_r3seen_$tag.log; kill $S 2>/dev/null; continue; }
    mkdir -p $out; t0=$(date +%s)
    env PARC_POLICY_URL=http://127.0.0.1:$PORT PARC_POLICY_PROTO=official PARC_EVAL=1 PARC_SEED0=200 PARC_INIT_OFF=$io PARC_TASKS_LENIENT=1 \
        PARC_TC=work/evalcfg/tc.json PARC_TASKS=$tf PARC_OUT=$out PARC_MODEL_PATH=$KIT/$M/$nm \
        PARC_T1_TASKS_CSV=work/t1csv/r3seen_$tag.csv ./venv/bin/python work/collect_dpo.py 4 $nt > work/logs/eval_r3seen_$tag.log 2>&1
    rc=$?; kill $S 2>/dev/null; wait $S 2>/dev/null; sleep 5
    n=$(ls $out/*.npz 2>/dev/null | wc -l | tr -d ' ')
    if [ $rc -eq 0 ] && [ $n -ge $(( nt * 95 / 100 )) ]; then
      touch $out/DONE; say "[$tag] 完了 $(( ($(date +%s) - t0) / 60 )) 分($n / $nt 課題)"
      ./venv/bin/python $R/compare_seen.py 2>&1 | tail -30
    else
      say "★ [$tag] 欠け(rc=$rc npz=$n / $nt)"; tail -5 work/logs/eval_r3seen_$tag.log
    fi
  fi
  # 次のジョブで使わないモデルは消す(base は最後にもう一度使うので、空きが足りるなら残す)
  nx=${JOBS[$((j + 1))]:-}; nx=${nx%%:*}
  if [ -n "$nx" ] && [ "$nx" != "$nm" ] && [ $(df -g ~ | awk 'NR==2{print $4}') -lt 22 ]; then say "次は $nx → $nm の重みを消す"; rm -rf $M/$nm; fi
done
say "R3_SEEN_EVAL_DONE"
