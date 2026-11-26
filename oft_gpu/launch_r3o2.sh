#!/bin/bash
# ★ 11/02 R3 の最後の box: OFT の T2 レッグ r3o2(ユーザーの指示)。
#   記録 records/2026-10-30/r3x.md「11/02 OFT へ」。init が変わる物差しでは OFT(R1 112・r2t1sel 110 / t2 160)が素の π(84)を大きく上回る。
#   組み立ては R2 の T2 提出物の元 r2t1sel(R1 から、R1 自身の成功例 stride 8 + 先生の手本 r2t1sel_files 1,343 本 stride 2 +
#   R1 の元データ pool_pi05 の 3 本に 1 本 stride 10、18k・lr 5e-5・batch 4 × accum 16)と同じにし、
#   R3 で作った T2 の新しい手本(r3gen/dgte_t2sm2 のうち boost_select と同じ作り手 = ラメキン・椀・皿の縁つまみ・DAgger の直し、221 本)を r3new(stride 1)で足す。
#   box_chain の R2 レッグはマニフェストの全プール(37)を ~/data に置く前提だが空きが 13GB → 要る 4 プールだけを /work/r2data に(版はマニフェストの固定)。
#   出発点 = R1(公開ベース Sylvest/openvla-7b-oft-finetuned-libero-plus-mixdata + f5rep ckpt_27000 を soup_from_adapters で焼く、box_chain の r1base_prepare と同じ)。
#   ckpt(LoRA アダプタ)は /work/runs_oft/r3o2_s0/ckpt_<N>(R3O2_SAVE ごと)。HF へは上げない(容量)。評価は oft_ruler_eval.sh。
#   usage: setsid nohup bash ~/r3x/launch_r3o2.sh >> ~/data/parc/r3o2.log 2>&1 < /dev/null &
set -uo pipefail
ROOT=/work; KIT=$ROOT/kit; P=$HOME/data/parc; PY=$HOME/venv_parc/bin/python; VENDOR=$KIT/finals_sub/vendor
LEG=${R3O2_LEG:-r3o2}; R2D=$ROOT/r2data; DD=$ROOT/data_$LEG; RUN=$ROOT/runs_oft/${LEG}_s0
STEPS=${R3O2_STEPS:-18000}; SAVE=${R3O2_SAVE:-4500}; LR=${R3O2_LR:-5e-5}; BATCH=${R3O2_BATCH:-4}; ACCUM=${R3O2_ACCUM:-16}
BASE_REPO=Sylvest/openvla-7b-oft-finetuned-libero-plus-mixdata
NEW_RE=${R3O2_NEW_RE:-'^(ppds(2[0-9]|3[0-9]|4[0-6])_i0|ramekin_i0|t2hole_bowl_i0|t2plate2?_i0|dagt2_fill_.+)$'}
say() { echo "$(date -u '+%m/%d %H:%M:%S') r3o2[$LEG]: $*"; }
gpu_free() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -dc 0-9; }
for t in "$HOME/hf_token_main.txt" "$P/.hf_token_data" "$P/.hf_token_data2"; do [ -s "$t" ] || { say "★ $t が無い"; exit 1; }; done
[ -f "$KIT/oft/train_oft_sft.py" ] && [ -d "$VENDOR" ] && [ -s "$KIT/work/evalcfg/r2t1sel_files.txt" ] && [ -d "$KIT/work/pool_teacher_sft" ] || { say "★ kit に学習器・vendor・r2t1sel の一覧・先生の手本のどれかが無い"; exit 1; }
for p in /proc/[0-9]*; do a=$(tr '\0' ' ' < "$p/cmdline" 2>/dev/null); case "$a" in *"--out $RUN"*) say "★ 既に学習が動いている(${p#/proc/})"; exit 1;; esac; done
mkdir -p "$ROOT/runs_oft"

# 1) 公開ベース(約 15GB)
if [ ! -f "$ROOT/oft_model/config.json" ]; then
  say "公開ベースを取る($BASE_REPO)"
  "$PY" -c "from huggingface_hub import snapshot_download as s; s('$BASE_REPO', local_dir='$ROOT/oft_model', max_workers=16)" > "$ROOT/oft_model_dl.log" 2>&1 \
    || { say "★ 公開ベースの取得に失敗($ROOT/oft_model_dl.log)"; exit 1; }
fi
# 2) R1 の重み(box_chain の r1base_prepare と同じ)
if [ ! -f "$ROOT/model_r1base/.complete" ]; then
  say "R1 の重みを焼く(公開ベース + f5rep ckpt_27000)"
  D=$ROOT/r1_adapter; rm -rf "$D" "$ROOT/model_r1base"; mkdir -p "$D"
  HF_TOKEN=$(tr -d '\n' < "$HOME/hf_token_main.txt") "$PY" - "$D" <<'PYR' || { say "★ f5rep ckpt_27000 の取得失敗"; exit 1; }
import os, sys
from huggingface_hub import snapshot_download
snapshot_download('katsukiono/parc2026-box', repo_type='dataset', token=os.environ['HF_TOKEN'], allow_patterns=['runs/f5rep/ckpt_27000/*'], local_dir=sys.argv[1])
PYR
  for _f in "$D"/runs/f5rep/ckpt_27000/*__*_checkpoint.pt; do [ -e "$_f" ] && mv "$_f" "$(dirname "$_f")/$(basename "$_f" | sed 's/__/--/')"; done
  "$PY" "$KIT/oft_gpu/soup_from_adapters.py" --base "$ROOT/oft_model" --a "$D/runs/f5rep/ckpt_27000" --b "$D/runs/f5rep/ckpt_27000" \
    --vendor "$VENDOR" --out "$ROOT/model_r1base" > "$ROOT/r1base.log" 2>&1 || { rm -rf "$ROOT/model_r1base"; say "★ R1 の重みの焼きに失敗($ROOT/r1base.log)"; exit 1; }
  rm -rf "$D"; touch "$ROOT/model_r1base/.complete"; say "  R1 の重み: $ROOT/model_r1base"
fi
# 3) R2 の 4 プール(マニフェストの版)
"$PY" - "$KIT/work/evalcfg/r2_manifest.json" "$R2D" "$P" <<'PYF' || { say "★ R2 のプールの取得に失敗"; exit 1; }
import json, os, sys
from huggingface_hub import snapshot_download
man, dst, P = sys.argv[1:4]
m = json.load(open(man)); tok = {"HF_DATA_USER/parc2026-data": f"{P}/.hf_token_data", "HF_DATA2_USER/parc2026-data2": f"{P}/.hf_token_data2"}
want = ("pool_mac_t12", "pool_mac_t12_rb", "pool_mac_t12_deep", "pool_pi05")
for repo, v in m["repos"].items():
    for name, info in v["pools"].items():
        if name not in want:
            continue
        files = info["files"]; path = info.get("path", name)
        have = sum(1 for f in files if os.path.exists(f"{dst}/{path}/{f}") and os.path.getsize(f"{dst}/{path}/{f}") == files[f])
        if have == len(files):
            print(f"  {name}: {have} 本(済み)"); continue
        snapshot_download(repo, repo_type="dataset", revision=v["revision"], token=open(tok[repo]).read().strip(),
                          allow_patterns=[f"{path}/*.npz"], local_dir=dst, max_workers=16)
        have = sum(1 for f in files if os.path.exists(f"{dst}/{path}/{f}") and os.path.getsize(f"{dst}/{path}/{f}") == files[f])
        print(f"  {name}: {have} / {len(files)} 本({info.get('bytes', 0) / 1e9:.1f}GB)")
        if have != len(files):
            raise SystemExit(f"★ {name} が欠けている")
PYF
# 4) 配合(r2tsel2 と同じ組み立て + r3new)
if [ ! -s "$DD/GROUPS.json" ]; then
  rm -rf "$DD"; mkdir -p "$DD/own" "$DD/teacher" "$DD/r3new" "$DD/r1data"
  n_own=0; for p_ in pool_mac_t12 pool_mac_t12_rb pool_mac_t12_deep; do
    [ -d "$R2D/$p_" ] || { [ "$p_" = pool_mac_t12_deep ] && continue; say "★ $p_ が無い"; exit 1; }
    for f_ in "$R2D/$p_"/*.npz; do case $f_ in *.objpos.npz) continue;; esac; ln -s "$f_" "$DD/own/${p_}__$(basename "$f_")"; n_own=$((n_own + 1)); done
  done
  n_t=0; n_miss=0; while read -r f_; do [ -n "$f_" ] || continue
    if [ -f "$KIT/work/pool_teacher_sft/$f_" ]; then ln -s "$KIT/work/pool_teacher_sft/$f_" "$DD/teacher/$f_"; n_t=$((n_t + 1)); else n_miss=$((n_miss + 1)); fi
  done < "$KIT/work/evalcfg/r2t1sel_files.txt"
  [ "$n_miss" = 0 ] || { say "★ r2t1sel の一覧の $n_miss 本が kit に無い"; exit 1; }
  n_new=$("$PY" - "$P/r3gen/dgte_t2sm2" "$DD/r3new" "$NEW_RE" <<'PYN'
import os, re, sys
src, dst, rx = sys.argv[1], sys.argv[2], re.compile(sys.argv[3]); n = 0
for name in sorted(os.listdir(src)):
    real = os.path.realpath(os.path.join(src, name))
    if not name.endswith(".npz") or not os.path.exists(real) or not rx.match(os.path.basename(os.path.dirname(real))):
        continue
    os.symlink(real, os.path.join(dst, f"{os.path.basename(os.path.dirname(real))}__{os.path.basename(real)}")); n += 1
print(n)
PYN
)
  n_r1=0; i_=0; for f_ in "$R2D/pool_pi05"/*.npz; do i_=$((i_ + 1)); [ $((i_ % 3)) = 0 ] || continue; ln -s "$f_" "$DD/r1data/$(basename "$f_")"; n_r1=$((n_r1 + 1)); done
  echo '{"own": 8, "teacher": 2, "r3new": 1, "r1data": 10}' > "$DD/GROUPS.json"; echo "{}" > "$ROOT/task_meta_$LEG.json"
  say "配合: R1 自身の成功例 $n_own(stride 8)+ 先生 r2t1sel $n_t(stride 2)+ R3 の新しい手本 ${n_new}(stride 1)+ R1 の元データ $n_r1(stride 10)"
  [ "${n_new:-0}" -gt 0 ] || { say "★ R3 の新しい手本が 0 本"; exit 1; }
fi
# 5) 学習(GPU の空き R3O2_NEED を待つ。T3 の π と評価サーバ 1 本と並ぶ)
for _ in $(seq 1 240); do [ "$(gpu_free)" -ge "${R3O2_NEED:-56000}" ] && break; sleep 30; done
say "学習 R1 → $STEPS step(batch $BATCH × accum $ACCUM・lr $LR・保存 $SAVE ごと)GPU の空き $(gpu_free) MiB"
( cd "$KIT" && PARC_CHUNK_STRIDE=8 PARC_BOOST_CAT="" PYTHONPATH="$KIT/oft" PARC_AUX_FAIL=0 ROOT="$ROOT" PARC_INSTR_FIX="$KIT/work/evalcfg/r3_instr_fix.json" \
    PARC_OFT_MODEL="$ROOT/oft_model" HF_HOME="$ROOT/hf" HF_HUB_CACHE="$ROOT/hf" MPLBACKEND=Agg \
    "$PY" "$KIT/oft/train_oft_sft.py" --save-opt --model "$ROOT/model_r1base" --vendor "$VENDOR" \
    --data "$DD" --loader "$KIT/work" --meta "$ROOT/task_meta_$LEG.json" --out "$RUN" --steps "$STEPS" --save-every "$SAVE" \
    --batch "$BATCH" --accum "$ACCUM" --lr "$LR" --seed 0 ) >> "$P/train_${LEG}_s0.log" 2>&1
rc=$?
say "学習 rc=$rc・ckpt: $(ls -d "$RUN"/ckpt_* 2>/dev/null | xargs -n1 basename 2>/dev/null | tr '\n' ' ')"
say "R3O2_DONE"
