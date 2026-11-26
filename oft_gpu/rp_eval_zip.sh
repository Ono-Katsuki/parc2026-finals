#!/bin/bash
# 提出 zip(既存レシピの f5 など)を Pod 上で bal と同じ物差し(t2 40 / t1_ruler 90 × 4 ep、seed 200〜)で測る。
#   bash rp_eval_zip.sh <zip> <leg 名(英字)> <step 数字> [port]
#   例: bash rp_eval_zip.sh /workspace/parc/zips/sub_f5.zip f5 2000 8120
# 結果は results/eval_<leg><step>_{t2,t1r}/ に置かれ、bal_curve.py --ab が同 step の列として拾う。
# runpod_train.sh の t12_eval と同じ env・引数(差はモデルの出所が zip なだけ)。
set -uo pipefail
ZIP=$1; LEG=$2; STEP=$3; PORT=${4:-8120}
ROOT=/workspace/parc; KIT=$ROOT/kit; LP=$ROOT/LIBERO-plus; P=$ROOT/state; RES=$P/results
VENV=/workspace/venv_parc; PY=$VENV/bin/python; VENDOR=$KIT/finals_sub/vendor
EVAL_EPS=${EVAL_EPS:-4}; EVAL_SEED0=${EVAL_SEED0:-200}
M=$ROOT/model_$LEG$STEP
say() { echo -e "\n########## $(date '+%m/%d %H:%M') $* ##########"; }
mkdir -p "$P/logs" "$P/t1csv" "$RES"

say "e1 zip 展開 → $M (policy/* と *_checkpoint.pt を平置き = bare サーバの期待レイアウト)"
if [ ! -e "$M/config.json" ]; then
  rm -rf "$M" "$ROOT/tmp_zip_$LEG"; mkdir -p "$M" "$ROOT/tmp_zip_$LEG"
  unzip -q "$ZIP" "model_weights/*" -d "$ROOT/tmp_zip_$LEG" || { echo "★ unzip 失敗"; exit 1; }
  cp -a "$ROOT/tmp_zip_$LEG/model_weights/policy/." "$M/"
  cp -a "$ROOT/tmp_zip_$LEG"/model_weights/*_checkpoint.pt "$M/"
  [ -d "$ROOT/tmp_zip_$LEG/model_weights/hf_cache" ] && cp -a "$ROOT/tmp_zip_$LEG/model_weights/hf_cache" "$M/hf_cache"
  rm -rf "$ROOT/tmp_zip_$LEG"
fi
ls "$M" | head -8; du -sh "$M" | cut -f1
sha256sum "$M/model.safetensors" 2>/dev/null | cut -c1-16 || ls "$M"/*.safetensors | head -2

export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl PYTHONPATH="$LP:$KIT" PARC_LIBERO="$LP"
for set in t2 t1r; do
  case $set in t2) tf=t2_tasks.txt; nt=40;; t1r) tf=t1_ruler_tasks.txt; nt=90;; esac
  name=${LEG}${STEP}_$set; out=$ROOT/eval_$name
  [ -f "$RES/eval_$name/DONE" ] && { echo "  [$name] 済み"; continue; }
  say "e2 $name (port $PORT, $tf × $EVAL_EPS ep)"
  env PARC_OFT_MODEL="$M" PYTHONPATH="$VENDOR:$KIT/oft" setsid "$PY" "$KIT/oft_gpu/oft_server_ab.py" --port "$PORT" > "$P/logs/srv12_$name.log" 2>&1 < /dev/null &
  SRV=$!
  for n in $(seq 1 180); do curl -s -o /dev/null "http://127.0.0.1:$PORT/" && break; grep -q Traceback "$P/logs/srv12_$name.log" && break; sleep 5; done
  curl -s -o /dev/null "http://127.0.0.1:$PORT/" || { echo "★ サーバ起動失敗"; tail -8 "$P/logs/srv12_$name.log"; kill $SRV 2>/dev/null; exit 1; }
  mkdir -p "$out"
  env PARC_POLICY_URL="http://127.0.0.1:$PORT" PARC_EVAL=1 PARC_SEED0="$EVAL_SEED0" \
    PARC_TC="$KIT/work/evalcfg/tc.json" PARC_TASKS="$KIT/work/evalcfg/$tf" \
    PARC_OUT="$out" PARC_MODEL_PATH="$M" PARC_T1_TASKS_CSV="$P/t1csv/$name.csv" \
    "$PY" "$KIT/work/collect_dpo.py" "$EVAL_EPS" "$nt" > "$P/logs/eval_$name.log" 2>&1
  rc=$?; kill $SRV 2>/dev/null; wait $SRV 2>/dev/null
  n=$(ls "$out"/*.npz 2>/dev/null | wc -l)
  if [ "$rc" -eq 0 ] && [ "$n" -gt 0 ]; then
    touch "$out/DONE"; rm -rf "$RES/eval_$name"; cp -r "$out" "$RES/"
    "$PY" - "$out" <<'EOF'
import glob, json, sys
import numpy as np
ok = n = col = 0
for f in glob.glob(sys.argv[1] + "/*.npz"):
    for e in json.loads(str(np.load(f, allow_pickle=True)["meta"]))["episodes"]:
        n += 1; ok += bool(e.get("success")) and not e.get("collided"); col += bool(e.get("collided"))
print(f"  → 成功 {ok}/{n} = {100*ok/max(n,1):.1f}%  衝突 {col}  ({len(glob.glob(sys.argv[1] + '/*.npz'))} タスク)")
EOF
  else
    echo "  ★ [$name] 空振り(rc=$rc npz=$n)"; tail -8 "$P/logs/srv12_$name.log"; tail -5 "$P/logs/eval_$name.log"
  fi
done
say "完了 $LEG$STEP。曲線: $PY $KIT/oft_gpu/bal_curve.py --ab $RES/ab_curve.md"
