#!/bin/zsh
# 10/08 夜 box の T3 ラストラン r2t3f の ckpt を Mac で測る(katsukiono adapters/r2t3f_s0/ckpt_N、4.5k ごと)。
#   講義(方策のデバッグ: まず学習データ上で GT と合うか、それから汎化)に合わせて 2 段:
#     (1) train-cond = 学習と同じ条件(終わりの状態そのまま・素の見た目)、40 課題から 20 × 1。ここで掴み・成功が出なければ「学習量不足」
#     (2) cond3 = 照明/背景+カメラ+ノイズを毎回全部 + 学習外の種 951 の公式風 init、40 課題 × 1
#   1 本 ≈ 2h なので、待っている間に新しい ckpt が来たら古いものは飛ばして最新を測る。焼いたモデルは work/r2t3f_srv(15GB、毎回上書き)。
cd ~/dev/PARC2026_pre
say() { echo "$(date '+%m/%d %H:%M') $*"; }
export PYTHONPATH=$HOME/dev/LIBERO-plus PARC_LIBERO=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw MAGICK_HOME=/opt/homebrew PYTHONUNBUFFERED=1
OUT=work/logs/r2t3f_mac; mkdir -p $OUT; PORT=8031; S=work/r2t3f_srv; DONE=$OUT/done.txt; touch $DONE
latest() {  # HF にある ckpt の step のうち、まだ測っていない最大
  HF_TOKEN=$(cat ~/.hf_token_main) ./venv/bin/python - $DONE <<'PY'
import os, sys
from huggingface_hub import HfApi
a = HfApi(token=os.environ["HF_TOKEN"]); done = set(open(sys.argv[1]).read().split())
try:
    st = [int(f.path.rsplit("_", 1)[1]) for f in a.list_repo_tree("katsukiono/parc2026-box", path_in_repo="adapters/r2t3f_s0", repo_type="dataset") if "/ckpt_" in f.path]
except Exception:
    st = []
ok = []
for s in st:
    names = {f.path.rsplit("/", 1)[1] for f in a.list_repo_tree("katsukiono/parc2026-box", path_in_repo=f"adapters/r2t3f_s0/ckpt_{s}", repo_type="dataset")}
    if "adapter_model.safetensors" in names and str(s) not in done:
        ok.append(s)
print(max(ok) if ok else "")
PY
}
run() {  # run <名前> <追加引数...>
  local name=$1; shift
  oft/venv/bin/python $S/policy_server.py --port $PORT > $OUT/srv_$name.log 2>&1 &
  local SRV=$!
  for i in $(seq 1 120); do curl -s -o /dev/null http://127.0.0.1:$PORT/ && break; grep -q Traceback $OUT/srv_$name.log && { say "★ $name のサーバ起動失敗"; kill $SRV; return 1; }; sleep 5; done
  grep -qi "could not load\|missing keys" $OUT/srv_$name.log && say "★ $name: 重みの読み込みに警告(ログを見ること)"
  venv/bin/python work/eval_t3_policy.py --bddl-dir work/t3_cond3 --meta work/t3_train/BENCH.json --server-url http://127.0.0.1:$PORT \
      --episodes 1 --max-steps 300 "$@" --out $OUT/$name.json > $OUT/$name.log 2>&1
  say "  $name: $(grep -E '累計' $OUT/$name.log | tail -1 | sed 's/.*累計/累計/') / $(grep -E '掴め|触れ' $OUT/$name.log | tail -2 | tr '\n' ' ')"
  kill $SRV; wait $SRV 2>/dev/null
}
while :; do
  n=$(latest)
  if [ -z "$n" ]; then
    grep -q "^90000$" $DONE && break
    sleep 300; continue
  fi
  say "ckpt_$n を取得して R1 の上に焼く"
  rm -rf work/adapters_r2t3f
  HF_TOKEN=$(cat ~/.hf_token_main) ./venv/bin/python - $n <<'PY' || { say "★ 取得失敗"; sleep 300; continue; }
import os, sys
from huggingface_hub import snapshot_download
snapshot_download("katsukiono/parc2026-box", repo_type="dataset", token=os.environ["HF_TOKEN"], allow_patterns=[f"adapters/r2t3f_s0/ckpt_{sys.argv[1]}/*"],
                  ignore_patterns=["*optimizer.pt"], local_dir="work/adapters_r2t3f")
PY
  AD=work/adapters_r2t3f/adapters/r2t3f_s0/ckpt_$n
  for f in $AD/*__*_checkpoint.pt(N); do mv $f ${f:h}/${${f:t}/__/--}; done
  rm -rf /tmp/r1model; mkdir -p /tmp/r1model
  for f in work/f5rep27000_srv/model_weights/policy/*; do ln -s "$PWD/$f" /tmp/r1model/; done
  ln -s "$PWD/work/f5rep27000_srv/model_weights/action_head--150000_checkpoint.pt" /tmp/r1model/
  ln -s "$PWD/work/f5rep27000_srv/model_weights/proprio_projector--150000_checkpoint.pt" /tmp/r1model/
  rm -rf $S; mkdir -p $S/model_weights
  oft/venv/bin/python oft_gpu/soup_from_adapters.py --base /tmp/r1model --a $AD --b $AD --vendor finals_sub/vendor \
      --out $S/model_weights/policy > $OUT/bake_$n.log 2>&1 || { say "★ 焼き失敗: $(tail -2 $OUT/bake_$n.log)"; echo $n >> $DONE; continue; }
  cp work/f5rep27000_srv/policy_server.py $S/; ln -sfn $PWD/work/f5rep27000_srv/vendor $S/vendor
  mv $S/model_weights/policy/action_head--150000_checkpoint.pt $S/model_weights/ 2>/dev/null
  mv $S/model_weights/policy/proprio_projector--150000_checkpoint.pt $S/model_weights/ 2>/dev/null
  ln -sfn $PWD/work/f5rep27000_srv/model_weights/hf_cache $S/model_weights/hf_cache
  touch $S/model_weights/policy/.complete
  say "ckpt_$n を測る(1) train-cond 20 課題"
  run r2t3f${n}_train --train-cond --limit 20
  say "ckpt_$n を測る(2) cond3 40 課題"
  run r2t3f${n}_cond3 --cond-hard --cond-seed 951 --init-dir work/t3_cond3_init --limit 0
  echo $n >> $DONE
done
say "R2T3F_MAC_DONE"
