#!/bin/bash
# ★ 11/03 T2 r3t2m5 = r3t2m4 41k(zip 4e83c9ee)から、今回の DAgger の直し(練習 → 先生 → 通しの手本 → 平滑化)を足して続ける。run.sh の 5) から呼ぶ。
#   選び出し dgte_t2sm3 = dgte_t2sm2(1 課題 1 本)のうち、今回直した課題だけ新しい手本に差し替え(優先 ppds50 > 51 > 52 > 通しの手本 dagt2_fill_41k、
#     r3t2m4 の --prefer と同じ「平滑化の強い順 → 平滑化できなかったら通しのまま」)。名前は <作り手>__<元の名前>(boost_select が作り手を読む)。
#   配合は r3t2m4 と同じ make_mix の引数。倍率は今回の新しい手本だけ(--src-re)・学習に占める割合が約 20% になる K(1〜8)。
#     11/03 前例: r3t1ms3 は新しい手本 32% で解けていた課題を忘れて不採用、r3t1ms4 は 9%。r3t2m4 は約 24%。→ 20% を事前に決める。
#   学習率は r3t2m4 と同じ山 1.03e-5・warmup 3.3%・cosine で 0(AdamW の状態は zip に無い = 新しい周期)。step は R3T2M5_STEPS(既定 20,000)、
#     ckpt は半分ごと。締め切り POD_DEADLINE の 1 時間前を過ぎたら学習に入らない。
#   評価は Mac の memG(採用の条件は records/2026-10-30/r3x.md の 11/03 夜に固定済み)。expert だけ HF HF_MODELS_USER pi/r3/r3t2m5/expert_<n> へ。
set -uo pipefail
P=$HOME/data/parc; K=/work/kit; PY=$HOME/venv_pi/bin/python; ST=$P/stamps_pod; TC=$K/work/evalcfg/tc.json
T2CATS='Robot Initial States,Sensor Noise,Camera Viewpoints,Objects Layout'
TAG=r3t2m5; MIX=/work/mix_r3_$TAG; RUN=/work/pi/runs/pi_$TAG; INIT=/work/t2_41k/policy; SEL=$P/r3gen/dgte_t2sm3
STEPS=${R3T2M5_STEPS:-20000}; LR=1.03e-5; SHARE=${R3T2M5_SHARE:-0.20}
DEADLINE=${POD_DEADLINE:-9999999999}
say() { echo "$(date -u '+%m/%d %H:%M:%S') t2train: $*"; }
[ -f $INIT/model.safetensors ] || { say "★ $INIT が無い"; exit 1; }

# 1) 選び出し dgte_t2sm3
if [ ! -f $SEL/.done ]; then
  rm -rf $SEL; mkdir -p $SEL
  $PY - $P/r3gen $SEL <<'PYS' || { say "★ 選び出し"; exit 1; }
import glob, json, os, sys
import numpy as np
G, out = sys.argv[1:3]
def tid(f):
    try:
        return json.loads(str(np.load(f, allow_pickle=True)["meta"]))["task_id"]
    except Exception:
        return None
new = {}
for src in ("ppds50_i0", "ppds51_i0", "ppds52_i0", "dagt2_fill_41k"):   # 優先の高い順
    for f in sorted(glob.glob(f"{G}/{src}/*.npz")):
        t = tid(f)
        if t and t not in new:
            new[t] = (src, f)
old = {}
for f in sorted(glob.glob(f"{G}/dgte_t2sm2/*.npz")):
    t = tid(f)
    if t:
        old.setdefault(t, []).append(f)
n_rep = n_add = n_keep = 0
for t, fs in old.items():
    if t in new:
        n_rep += 1; continue
    for f in fs:
        os.symlink(f, os.path.join(out, os.path.basename(f))); n_keep += 1
for t, (src, f) in new.items():
    if t not in old:
        n_add += 1
    os.symlink(f, os.path.join(out, f"{src}__{os.path.basename(f)}"))
by = {}
for src, _ in new.values():
    by[src] = by.get(src, 0) + 1
print(f"  dgte_t2sm2 {sum(len(v) for v in old.values())} 本({len(old)} 課題)→ 差し替え {n_rep}・追加 {n_add}・そのまま {n_keep}・新しい手本 {len(new)} {by}")
PYS
  touch $SEL/.done
fi
NNEW=$(ls $SEL | grep -cE '^(ppds5[0-2]_i0|dagt2_fill_41k)__')
NALL=$(ls $SEL | grep -c 'npz$')
say "選び出し $NALL 本(今回の新しい手本 $NNEW)"
[ "$NNEW" -ge 20 ] || { say "★ 新しい手本が $NNEW 本しか無い → 学習しない(DAgger の段を見直す)"; exit 1; }

# 2) 配合 + 倍率
if [ ! -f $MIX/BOOST.json ]; then
  rm -rf $MIX; : > /work/holdout_none.txt
  $PY $K/oft_gpu/make_mix.py --leg bal --cap 3000 --max-dup 1 --task-cap 0 --cats "$T2CATS" --jerk-drop 0 --l90-share 0 --ruler-init-min 0 \
    --sources $SEL --jerk-cache /work/pi/jerk_cache_t2.json --tc $TC --out $MIX --meta-out /work/pi/mix_meta_$TAG.json > $P/r3_mix_$TAG.log 2>&1 \
    || { say "★ make_mix"; tail -5 $P/r3_mix_$TAG.log; exit 1; }
  RX='^(ppds5[0-2]_i0|dagt2_fill_41k)$'
  # 新しい手本が配合で何本(多重度の合計)かを --dry で数え、割合が SHARE になる K を決める
  KB=$($PY - $MIX "$RX" "$SHARE" <<'PYK'
import json, re, sys, os
from pathlib import Path
mix, rx, share = Path(sys.argv[1]), re.compile(sys.argv[2]), float(sys.argv[3])
g = json.loads((mix / "GROUPS.json").read_text()); new = tot = 0
for grp in g:
    sp = mix / grp / "SELECT.json"
    if not sp.is_file():
        continue
    for name, eps in json.loads(sp.read_text()).items():
        m = sum(int(v) for v in eps.values())
        src = name.split("__")[0] if "__" in name else ""
        real = os.path.realpath(mix / grp / name)
        src = Path(real).parent.name if not Path(real).parent.name.startswith("dgte_") else Path(real).name.split("__")[0]
        tot += m; new += m if rx.match(src) else 0
old = tot - new
k = round(share * old / ((1 - share) * new)) if new else 1
print(max(1, min(8, k)), new, tot)
PYK
)
  read -r KK NEW0 TOT0 <<< "$KB"
  say "配合: 全 $TOT0・新しい手本 $NEW0 → 倍率 K=$KK(目標の割合 $SHARE)"
  $PY $K/oft_gpu/boost_select.py $MIX $KK --src-re "$RX" >> $P/r3_mix_$TAG.log 2>&1 || { say "★ boost"; exit 1; }
  tail -3 $P/r3_mix_$TAG.log
fi

# 3) ベンチ → 学習
COMMON=(--policy $INIT --data $MIX --labels $K/work/pool_labels.csv --holdout 0 --holdout-file /work/holdout_none.txt
        --device cuda --suffix-dtype fp32 --lr $LR --surface expert --k-noise 1 --batch 8)
export HF_HUB_CACHE=$K/finals_pi/model_weights/hf_cache/hub HF_HUB_OFFLINE=1 PARC_REC_JOINT=1
if [ ! -f $ST/t2_bench ]; then
  ( cd $K && $PY work/train_sft_pi05_fast.py "${COMMON[@]}" --bench 20 --out /work/pi/bench_$TAG ) > $P/bench_$TAG.log 2>&1
  grep -q "ベンチ完了" $P/bench_$TAG.log || { say "★ T2 のベンチが通らない"; grep -aE "Error|memory" $P/bench_$TAG.log | tail -3; exit 1; }
  grep -aE "秒/step|学習対象" $P/bench_$TAG.log | tail -2; rm -rf /work/pi/bench_$TAG; touch $ST/t2_bench
fi
if [ ! -f $RUN/checkpoint/model.safetensors ]; then
  [ "$(date +%s)" -lt $((DEADLINE - 3600)) ] || { say "★ 締め切りまで 1 時間を切った → 学習に入らない"; exit 1; }
  say "学習 $STEPS step(lr $LR・ckpt $((STEPS / 2)))"
  ( cd $K && $PY work/train_sft_pi05_fast.py "${COMMON[@]}" --steps $STEPS --ckpt-steps $((STEPS / 2)) --resume-dir $P/resume_r3/$TAG \
      --save-full --out $RUN ) >> $P/r3_train_$TAG.log 2>&1 || { say "★ 学習が落ちた"; tail -5 $P/r3_train_$TAG.log; df -h /workspace | tail -1; exit 1; }
fi

# 4) expert → HF
for d in $RUN/ckpt_$((STEPS / 2)) $RUN/checkpoint; do
  n=$(basename $d); [ "$n" = checkpoint ] && n=$STEPS
  [ -f $ST/hfx_${TAG}_$n ] && continue
  [ -f $d/model.safetensors ] || { say "★ $d が無い"; continue; }
  rm -rf /work/exp_$TAG/expert_$n
  $PY $K/oft_gpu/export_expert.py $d /work/exp_$TAG/expert_$n && HF_TOKEN=$(cat $P/.hf_token_models) $PY - /work/exp_$TAG/expert_$n "pi/r3/$TAG/expert_$n" <<'PYU' && touch $ST/hfx_${TAG}_$n && say "expert_$n → HF pi/r3/$TAG/"
import sys
from huggingface_hub import HfApi
HfApi().upload_folder(folder_path=sys.argv[1], path_in_repo=sys.argv[2], repo_id="HF_MODELS_USER/parc2026-models", repo_type="dataset", commit_message=f"pod1103 {sys.argv[2]} (expert only)")
PYU
done
cp $MIX/MIX.md $P/r3_mix_$TAG.md 2>/dev/null
HF_TOKEN=$(cat $P/.hf_token_models) $PY -c "
from huggingface_hub import HfApi
api = HfApi()
for f in ['$P/r3_mix_$TAG.md', '$P/r3_mix_$TAG.log', '$MIX/BOOST.json']:
    api.upload_file(path_or_fileobj=f, path_in_repo='data/pod1103/' + f.split('/')[-1].replace('BOOST', 'BOOST_$TAG'), repo_id='HF_MODELS_USER/parc2026-models', repo_type='dataset')" || true
# 5) ★ 11/04 Pod(EGL)で T2 の判定: r3t2m5 最終 vs r3t2m4 41k を T2 memG(r3t2m_memE.txt = r3t2m3_memE)で並べて測る(各サーバ 2 本)
if [ -f $RUN/checkpoint/model.safetensors ] && [ "$(date +%s)" -lt $((DEADLINE - 1800)) ]; then   # ★ 11/04 見張りの停止は締め切り + 1h → 評価 1.5h が収まる最後は締め切り − 30 分
  say "T2 の memG(r3t2m5 vs 41k)"
  bash $K/oft_gpu/pod1103/pod_memg.sh r3t2m4c41000 $INIT $P/r3t2m_memE.txt 2 8600 >> $P/pod_t2eval.log 2>&1 &
  A=$!
  bash $K/oft_gpu/pod1103/pod_memg.sh ${TAG}c$STEPS $RUN/checkpoint $P/r3t2m_memE.txt 2 8604 >> $P/pod_t2eval.log 2>&1 &
  B=$!
  wait $A $B
  { echo "== Pod T2 memG: $TAG $STEPS vs r3t2m4 41k"; $PY $K/oft_gpu/pair_compare.py $P/results/memg_${TAG}c$STEPS $P/results/memg_r3t2m4c41000 $P/r3t2m_memE.txt --names $TAG,41k 2>&1 | tail -8; } | tee -a $P/pod_compare.txt
  ( cd $P/results && tar -cf /work/pod_memg_t2.tar memg_${TAG}c$STEPS memg_r3t2m4c41000 )
  HF_TOKEN=$(cat $P/.hf_token_models) $PY -c "
from huggingface_hub import HfApi
api = HfApi()
api.upload_file(path_or_fileobj='/work/pod_memg_t2.tar', path_in_repo='data/pod1103/pod_memg_t2.tar', repo_id='HF_MODELS_USER/parc2026-models', repo_type='dataset')
api.upload_file(path_or_fileobj='$P/pod_compare.txt', path_in_repo='data/pod1103/pod_compare.txt', repo_id='HF_MODELS_USER/parc2026-models', repo_type='dataset')" || say "★ T2 の memG の結果を HF へ上げられない"
else
  say "★ T2 の memG は飛ばす(最終 ckpt が無いか締め切りまで 1.5h を切った)"
fi
say "T2TRAIN_DONE"
