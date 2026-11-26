#!/bin/zsh
# 10/08 夜(ユーザーの指示)。評価(MPS、RAM を食う)→ データ作り(sim 4 本)の直列。
#   評価: T3 パイロット r2t3p 4.5k(katsukiono adapters/r2t3p_pod/ckpt_4500)を R1 の上に焼き、
#     (a) T3 ベンチ 34 × 1(300 step、10/03 の R1 0/34・掴み 6 と同じ条件。パイロットはベンチ課題も学習したので「覚えたか」)
#     (b) 同じ課題・初めて見る条件(eval_t3_policy --cond、34 × 2、学習に無い種のずらし + 見た目の変種)を R1 とパイロットで
#   データ: 見た目の変種 2 回目(59 課題 × 12、種 500〜)→ pool_t3v2、手本の無いベンチ 13 課題を候補を増やして → pool_t3b2。各 HF_DATA2_USER へ
cd ~/dev/PARC2026_pre
say() { echo "$(date '+%m/%d %H:%M') $*"; }
export PYTHONPATH=$HOME/dev/LIBERO-plus PARC_LIBERO=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw MAGICK_HOME=/opt/homebrew PYTHONUNBUFFERED=1
OUT=work/logs/t3e_1008; mkdir -p $OUT; PORT=8017
say "1) パイロットのアダプタ(1.4GB)を取得して R1 の上に焼く(work/r2t3p4k_srv、15GB)"
if [ ! -f work/r2t3p4k_srv/model_weights/policy/.complete ]; then
  HF_TOKEN=$(cat ~/.hf_token_main) ./venv/bin/python - <<'PY' || { say "★ 取得失敗"; exit 1; }
import os
from huggingface_hub import snapshot_download
snapshot_download("katsukiono/parc2026-box", repo_type="dataset", token=os.environ["HF_TOKEN"], allow_patterns=["adapters/r2t3p_pod/ckpt_4500/*"], local_dir="work/adapters_pod")
PY
  AD=work/adapters_pod/adapters/r2t3p_pod/ckpt_4500
  for f in $AD/*__*_checkpoint.pt(N); do mv $f ${f:h}/${${f:t}/__/--}; done
  rm -rf /tmp/r1model; mkdir -p /tmp/r1model
  for f in work/f5rep27000_srv/model_weights/policy/*; do ln -s "$PWD/$f" /tmp/r1model/; done
  ln -s "$PWD/work/f5rep27000_srv/model_weights/action_head--150000_checkpoint.pt" /tmp/r1model/
  ln -s "$PWD/work/f5rep27000_srv/model_weights/proprio_projector--150000_checkpoint.pt" /tmp/r1model/
  rm -rf work/r2t3p4k_srv; mkdir -p work/r2t3p4k_srv/model_weights
  oft/venv/bin/python oft_gpu/soup_from_adapters.py --base /tmp/r1model --a $AD --b $AD --vendor finals_sub/vendor \
      --out work/r2t3p4k_srv/model_weights/policy > $OUT/bake.log 2>&1 || { say "★ 焼き失敗: $(tail -2 $OUT/bake.log)"; exit 1; }
  S=work/r2t3p4k_srv
  cp work/f5rep27000_srv/policy_server.py $S/; ln -sfn $PWD/work/f5rep27000_srv/vendor $S/vendor
  mv $S/model_weights/policy/action_head--150000_checkpoint.pt $S/model_weights/ 2>/dev/null
  mv $S/model_weights/policy/proprio_projector--150000_checkpoint.pt $S/model_weights/ 2>/dev/null
  ln -sfn $PWD/work/f5rep27000_srv/model_weights/hf_cache $S/model_weights/hf_cache
  touch $S/model_weights/policy/.complete
fi
say "  焼き済み: $(du -sh work/r2t3p4k_srv | cut -f1)"

run() {  # run <名前> <サーバ dir> <bench|cond> <episodes>
  local name=$1 srv=$2 mode=$3 eps=$4 SRV
  [ -s $OUT/${name}_$mode.json ] && { say "  $name $mode は済み"; return 0; }
  oft/venv/bin/python $srv/policy_server.py --port $PORT > $OUT/srv_$name.log 2>&1 &
  SRV=$!
  for i in $(seq 1 120); do curl -s -o /dev/null http://127.0.0.1:$PORT/ && break; grep -q Traceback $OUT/srv_$name.log && { say "★ $name のサーバ起動失敗"; kill $SRV; return 1; }; sleep 5; done
  say "  $name $mode 開始"
  venv/bin/python work/eval_t3_policy.py --bddl-dir work/t3_bench --server-url http://127.0.0.1:$PORT --limit 0 --episodes $eps \
      --max-steps 300 $( [ $mode = cond ] && echo --cond ) --out $OUT/${name}_$mode.json > $OUT/${name}_$mode.log 2>&1
  say "  $name $mode: $(grep -E '★ 成功|掴めた|done が立った' $OUT/${name}_$mode.log | tr '\n' ' ')"
  kill $SRV 2>/dev/null; sleep 15
}
say "2) 評価"
run r2t3p4k work/r2t3p4k_srv bench 1
run r2t3p4k work/r2t3p4k_srv cond 2
run r1 work/f5rep27000_srv cond 2
say "EVAL_DONE"

say "3) データ: 見た目の変種 2 回目(pool_t3v2)"
sed -e 's#--seed $((400+i))#--seed $((500+i))#' -e 's#pool_t3v#pool_t3v2#g' -e 's#t3v_\$i.log#t3v2_$i.log#' -e 's#t3v_\[0-3\].log#t3v2_[0-3].log#' \
    -e 's#T3V_DONE#T3V2_DONE#; s#T3V_ABORT#T3V2_ABORT#' work/teacher/t3v_run.sh > work/teacher/t3v2_run.sh
zsh work/teacher/t3v2_run.sh > work/logs/t3v2_run.log 2>&1
say "  $(tail -1 work/logs/t3x_done.log)"
say "4) データ: 手本の無いベンチ課題(候補 16)→ pool_t3b2"
DONE_B=$(ls work/pool_t3b/*.npz | xargs -n1 basename | sed 's/__i[0-9]*\.npz$//' | sort -u)
sed -e "s#^NAMES=.*#NAMES=\$(ls work/t3_bench/*.bddl | xargs -n1 basename | sed 's/\\\\.bddl\$//' | grep -vE 'drawer|microwave|wine_bottle' | grep -vxF -f /tmp/t3b_done.txt | tr '\\\\n' '|' | sed 's/|\$//')#" \
    -e 's#--inits 12 --jitter 2#--inits 12 --jitter 2 --max-cand 16#' -e 's#--seed $((300+i))#--seed $((600+i))#' \
    -e 's#pool_t3b#pool_t3b2#g' -e 's#t3b_\$i.log#t3b2_$i.log#' -e 's#t3b_\[0-3\].log#t3b2_[0-3].log#' -e 's#T3B_DONE#T3B2_DONE#; s#T3B_ABORT#T3B2_ABORT#' \
    work/teacher/t3b_run.sh > work/teacher/t3b2_run.sh
echo "$DONE_B" > /tmp/t3b_done.txt
zsh work/teacher/t3b2_run.sh > work/logs/t3b2_run.log 2>&1
say "  $(tail -1 work/logs/t3x_done.log)"
say "NIGHT_DONE"
