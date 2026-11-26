#!/bin/bash
# 10/07 Runpod(RTX PRO 6000 96GB)で 2 本の学習だけを回す(評価は box/Mac。ユーザーの指示)。
#   r2tsel2: box の 9k(HF_MODELS_USER adapters/r2tsel2_s0、AdamW・乱数込み)の続きから 18k(4.5k ごと保存)
#   r2t1sel: r2tsel2 と同じ組み立てで先生の手本を T1 のカテゴリ(RIS・背景・照明)の 1,343 本に絞る、R1 から 18k
#   レシピは box のラストランと同一: batch 4 × accum 16・lr 5e-5(定数)・seed 0・先生 stride 2・own stride 8・R1 元データ 3 つに 1 つ stride 10・
#   PARC_MAX_STEPS=250 / REL 1.5。2 本は直列(r2tsel2 の 9k 分 → r2t1sel の 18k 分)。
#   トークンは /workspace/tok/{main,data,data2,models}(Mac から scp、値は表示しない)。kit と成果は katsukiono/parc2026-box(code/kit.tar.zst・adapters/<leg>_pod/)。
#   使い方: setsid nohup bash /workspace/w/kit/oft_gpu/pod1007/rp_r2ext.sh > /workspace/w/run.log 2>&1 < /dev/null &
set -uo pipefail
W=/workspace/w; KIT=$W/kit; VB=/workspace/vb; VENV=$W/venv; PY=$VENV/bin/python; TOK=/workspace/tok
export HF_HOME=/workspace/hf HF_HUB_CACHE=/workspace/hf
VENDOR=$KIT/finals_sub/vendor
log() { echo "$(date '+%m/%d %H:%M') $*"; }
T0=$(date +%s); cost() { echo "経過 $(( ($(date +%s) - T0) / 60 )) 分"; }
mkdir -p "$W/logs" "$W/runs" /workspace/dl
for t in main data data2 models; do [ -s "$TOK/$t" ] || { log "★ $TOK/$t が無い"; exit 1; }; done
cp "$TOK/data" "$TOK/.hf_token_data"; cp "$TOK/data2" "$TOK/.hf_token_data2"
dl() { HF_TOKEN=$(cat "$TOK/$1") "$VB/bin/python" - "${@:2}"; }

log "0) apt / 起動用 venv"
command -v zstd >/dev/null || { apt-get update -qq >/dev/null 2>&1; apt-get install -y -qq zstd >/dev/null 2>&1; }
[ -x "$VB/bin/python" ] || { python3 -m venv "$VB" && "$VB/bin/pip" install -q huggingface_hub; }

log "1) kit"
if [ ! -f "$KIT/oft/train_oft_sft.py" ]; then
  f=$(dl main <<'PY'
import os
from huggingface_hub import hf_hub_download
print(hf_hub_download("katsukiono/parc2026-box", "code/kit.tar.zst", repo_type="dataset", local_dir="/workspace/dl", token=os.environ["HF_TOKEN"]))
PY
) || exit 1
  mkdir -p "$KIT" && tar --zstd --no-same-owner -xf "$f" -C "$KIT" && rm -f "$f"
fi
for f in work/evalcfg/r2tsel2_files.txt work/evalcfg/r2t1sel_files.txt work/pool_teacher_sft finals_sub/vendor oft_gpu/r2_prep_data.py; do
  [ -e "$KIT/$f" ] || { log "★ kit に $f が無い"; exit 1; }; done

log "2) venv(torch cu130 + 学習の依存。シミュレータは入れない)— $(cost)"
if [ ! -f "$VENV/ok" ]; then
  rm -rf "$VENV"   # 作りかけ(ok の印なし)は作り直す
  command -v uv >/dev/null || pip install -q uv >/dev/null 2>&1
  uv venv --python 3.10 --seed "$VENV" || exit 1   # ★ box と同じ 3.10(イメージの python3 は 3.12)
  "$VENV/bin/pip" install -q --upgrade pip
  "$VENV/bin/pip" install -q torch==2.11.0 torchvision --index-url https://download.pytorch.org/whl/cu130 || exit 1
  grep -viE "^(torch|transformers)" "$KIT/oft/requirements.no-torch-pin.txt" > /tmp/req_oft.txt || true
  "$VENV/bin/pip" install -q -r /tmp/req_oft.txt || exit 1
  "$VENV/bin/pip" install -q peft==0.11.1 safetensors "timm==0.9.16" einops numpy==1.26.4 scipy==1.15.3 opencv-python-headless==4.11.0.86 || exit 1
  # ★ box_setup.sh と同じくピンを戻す(peft などが tokenizers 0.23 を引き込み、fork 4.40.1 が import で落ちる。10/07 Pod で実際に落ちた)
  "$VENV/bin/pip" install -q tokenizers==0.19.1 huggingface_hub==0.23.0 "timm==0.9.16" || exit 1
  "$PY" -c "import tokenizers; assert tokenizers.__version__.startswith('0.19'), tokenizers.__version__" || { log "★ tokenizers のピンが戻らない"; exit 1; }
  [ "$(grep -c 'Moo Jin' "$VENDOR/transformers/models/llama/modeling_llama.py")" -ge 1 ] || { log "★ vendor が fork でない"; exit 1; }
  PYTHONPATH="$VENDOR" "$PY" -c "import torch, transformers, peft; assert torch.cuda.is_available(); print(torch.__version__, torch.cuda.get_device_name(0), transformers.__file__)" || exit 1
  touch "$VENV/ok"
fi

log "3) 公開ベース(oft_model 15GB)・R1 のアダプタ(f5rep ckpt_27000)・r2tsel2 の 9k(AdamW 込み)— $(cost)"
[ -f "$W/oft_model/config.json" ] || dl main <<'PY' || exit 1
from huggingface_hub import snapshot_download
snapshot_download("Sylvest/openvla-7b-oft-finetuned-libero-plus-mixdata", local_dir="/workspace/w/oft_model", max_workers=16)
PY
[ -d "$W/r1_adapter/runs/f5rep/ckpt_27000" ] || dl main <<'PY' || exit 1
import os
from huggingface_hub import snapshot_download
snapshot_download("katsukiono/parc2026-box", repo_type="dataset", token=os.environ["HF_TOKEN"], allow_patterns=["runs/f5rep/ckpt_27000/*"], local_dir="/workspace/w/r1_adapter")
PY
for _f in "$W"/r1_adapter/runs/f5rep/ckpt_27000/*__*_checkpoint.pt; do [ -e "$_f" ] && mv "$_f" "$(dirname "$_f")/$(basename "$_f" | sed 's/__/--/')"; done
if [ ! -s "$W/res_r2tsel2/optimizer.pt" ]; then
  dl models <<'PY' || exit 1
import os
from huggingface_hub import snapshot_download
snapshot_download("HF_MODELS_USER/parc2026-models", repo_type="dataset", token=os.environ["HF_TOKEN"], allow_patterns=["adapters/r2tsel2_s0/*"], ignore_patterns=["adapters/r2tsel2_s0/ckpt_4500/*"], local_dir="/workspace/w/res_dl")
PY
  rm -rf "$W/res_r2tsel2"; mv "$W/res_dl/adapters/r2tsel2_s0" "$W/res_r2tsel2"; rm -rf "$W/res_dl"
  for _f in "$W"/res_r2tsel2/*__*_checkpoint.pt; do [ -e "$_f" ] && mv "$_f" "$(dirname "$_f")/$(basename "$_f" | sed 's/__/--/')"; done
fi
grep -q '"step": 9000' "$W/res_r2tsel2/trainer_state.json" || { log "★ r2tsel2 の再開点が 9000 でない"; exit 1; }

log "4) R1 の重みを焼く — $(cost)"
if [ ! -f "$W/model_r1base/.complete" ]; then
  rm -rf "$W/model_r1base"
  PYTHONPATH="$VENDOR" "$PY" "$KIT/oft_gpu/soup_from_adapters.py" --base "$W/oft_model" --a "$W/r1_adapter/runs/f5rep/ckpt_27000" \
    --b "$W/r1_adapter/runs/f5rep/ckpt_27000" --vendor "$VENDOR" --out "$W/model_r1base" > "$W/logs/r1base.log" 2>&1 || { log "★ R1 の焼き失敗"; tail -5 "$W/logs/r1base.log"; exit 1; }
  touch "$W/model_r1base/.complete"
fi

log "5) データ(マニフェストの 4 プールだけ、16GB、照合つき)— $(cost)"
R2_DATA=$W/pools
"$VB/bin/python" - "$KIT/work/evalcfg/r2_manifest.json" "$W/man4.json" <<'PY'
import json, sys
m = json.load(open(sys.argv[1])); want = {"pool_mac_t12", "pool_mac_t12_rb", "pool_mac_t12_deep", "pool_pi05"}
for r in m["repos"].values():
    r["pools"] = {k: v for k, v in r["pools"].items() if k in want}
m["repos"] = {k: v for k, v in m["repos"].items() if v["pools"]}
json.dump(m, open(sys.argv[2], "w"))
print("  プール", sorted(k for r in m["repos"].values() for k in r["pools"]))
PY
"$VB/bin/python" "$KIT/oft_gpu/r2_prep_data.py" fetch "$W/man4.json" "$R2_DATA" "$TOK" || { log "★ データの取得・照合失敗"; exit 1; }

build() {  # build <leg> <一覧> <ロケール>  r2_legs.sh の r2tsel2 と同じ組み立て(一覧だけ差し替え)
  local leg=$1 lst=$2 dd=$W/data_$1 p_ f_ n_own=0 n_t=0 n_r1=0 i_=0
  rm -rf "$dd"; mkdir -p "$dd/own" "$dd/teacher" "$dd/r1data"
  export LC_ALL=$3
  for p_ in pool_mac_t12 pool_mac_t12_rb pool_mac_t12_deep; do
    for f_ in "$R2_DATA/$p_"/*.npz; do
      case $f_ in *.objpos.npz) continue;; esac
      ln -s "$f_" "$dd/own/${p_}__$(basename "$f_")"; n_own=$((n_own + 1))
    done
  done
  while read -r f_; do
    [ -n "$f_" ] || continue
    [ -f "$KIT/work/pool_teacher_sft/$f_" ] || { echo "★ $f_ が kit に無い"; return 1; }
    ln -s "$KIT/work/pool_teacher_sft/$f_" "$dd/teacher/$f_"; n_t=$((n_t + 1))
  done < "$lst"
  for f_ in "$R2_DATA/pool_pi05"/*.npz; do
    i_=$((i_ + 1)); [ $((i_ % 3)) = 0 ] || continue
    ln -s "$f_" "$dd/r1data/$(basename "$f_")"; n_r1=$((n_r1 + 1))
  done
  unset LC_ALL
  echo '{"own": 8, "teacher": 2, "r1data": 10}' > "$dd/GROUPS.json"; echo "{}" > "$W/task_meta_$leg.json"
  log "  配合 $leg($3): own $n_own・先生 $n_t・R1 元データ $n_r1"
}
train() {  # train <leg> <出発の重み> [--resume dir]
  local leg=$1 base=$2; shift 2
  PARC_OFT_MODEL="$W/oft_model" PARC_MAX_STEPS=250 PARC_MAX_STEPS_REL=1.5 PARC_CHUNK_STRIDE=8 PYTHONPATH="$KIT/oft" \
    "$PY" "$KIT/oft/train_oft_sft.py" --model "$base" --vendor "$VENDOR" --data "$W/data_$leg" --loader "$KIT/work" \
    --meta "$W/task_meta_$leg.json" --out "$W/runs/${leg}_s0" --steps 18000 --save-every 4500 \
    --batch 4 --accum 16 --lr 5e-5 --seed 0 --save-opt "$@"
}

log "6) r2tsel2 の続きの配合が box と同じか(n_main 333,756)を --resume-check の前に数える — $(cost)"
ok=0; loc=C.UTF-8; TS_PID=""
if [ -s "$W/runs/r2tsel2_s0/ckpt_18000/adapter_model.safetensors" ]; then
  log "  r2tsel2 の ckpt_18000 は済み → 飛ばす(コンテナ起動し直し後)"; ok=2
fi
for loc in $( [ $ok = 2 ] || echo C.UTF-8 en_US.UTF-8 C ); do
  build r2tsel2 "$KIT/work/evalcfg/r2tsel2_files.txt" $loc || exit 1
  # 学習を 1 step 目の手前まで(n_main の照合で止まるか、読み込み完了で印)。照合は train_oft_sft の --resume が行う
  train r2tsel2 "$W/model_r1base" --resume "$W/res_r2tsel2" > "$W/logs/probe_$loc.log" 2>&1 &
  pid=$!
  while kill -0 $pid 2>/dev/null; do
    grep -q -- "--resume: step 9001" "$W/logs/probe_$loc.log" && { ok=1; break; }
    grep -q -- "--resume: n_main が違う\|--resume: 配合" "$W/logs/probe_$loc.log" && break
    sleep 20
  done
  if [ $ok = 1 ]; then log "  ロケール $loc で一致 → このまま学習を続ける(pid $pid)"; TS_PID=$pid; break; fi
  kill $pid 2>/dev/null; wait $pid 2>/dev/null
  log "  ロケール $loc では合わない: $(grep -m1 '★' "$W/logs/probe_$loc.log")"
done
[ $ok -ge 1 ] || { log "★ r2tsel2 の配合を box と同じにできない → r2tsel2 は止める(r2t1sel だけ回す)"; TS_PID=""; }
[ $ok = 2 ] && loc=C.UTF-8
rc1=-; [ $ok = 2 ] && rc1=0; if [ -n "$TS_PID" ]; then log "  r2tsel2: 学習中(log $W/logs/probe_$loc.log)"; wait $TS_PID; rc1=$?; fi
log "  r2tsel2 の終わり rc=$rc1 — $(cost)"

log "7) r2t1sel(R1 から 18k。VRAM を分け合わないよう r2tsel2 の後に直列)— $(cost)"
build r2t1sel "$KIT/work/evalcfg/r2t1sel_files.txt" "${loc:-C.UTF-8}" || exit 1
if [ -s "$W/runs/r2t1sel_s0/ckpt_18000/adapter_model.safetensors" ]; then rc2=0; log "  r2t1sel の ckpt_18000 は済み"
else rm -rf "$W/runs/r2t1sel_s0"; train r2t1sel "$W/model_r1base" > "$W/logs/train_r2t1sel.log" 2>&1; rc2=$?; fi
log "学習の終わり: r2tsel2 rc=$rc1 / r2t1sel rc=$rc2 — $(cost)"

[ "$rc2" = 0 ] || [ "$rc1" = 0 ] || { log "★ 2 本とも学習が落ちた(r2tsel2 rc=$rc1 / r2t1sel rc=$rc2)→ 上げずに止まる"; exit 1; }
log "8) HF へ(katsukiono/parc2026-box adapters/<leg>_pod/ckpt_N。AdamW は 18k だけ。10/07 に 74GB 空けた)"
dl main "$W/runs" <<'PY'
import os, sys
from huggingface_hub import HfApi
api = HfApi(token=os.environ["HF_TOKEN"]); R = "katsukiono/parc2026-box"
order = [("r2tsel2", 18000), ("r2t1sel", 18000), ("r2t1sel", 9000), ("r2tsel2", 13500), ("r2t1sel", 13500), ("r2t1sel", 4500)]
for leg, st in order:
    ck = f"{sys.argv[1]}/{leg}_s0/ckpt_{st}"
    if not os.path.isdir(ck):
        print(f"  {leg} ckpt_{st}: 無い", flush=True); continue
    dst = f"adapters/{leg}_pod/ckpt_{st}"; ign = [] if st == 18000 else ["optimizer.pt"]
    try:
        api.upload_folder(folder_path=ck, path_in_repo=dst, repo_id=R, repo_type="dataset", ignore_patterns=ign, commit_message=f"pod 10/07 {dst}")
    except Exception as e:
        print(f"  ★ {dst}: 上げられない({type(e).__name__} {str(e)[:100]})→ 以降は Pod の /workspace/w/runs に残す", flush=True); break
    have = {f.path.rsplit("/", 1)[1] for f in api.list_repo_tree(R, path_in_repo=dst, repo_type="dataset")}
    loc = {f for f in os.listdir(ck) if not (ign and f == "optimizer.pt")}
    print(f"  {dst}: {'OK' if loc <= have else '★ 欠け ' + str(loc - have)}", flush=True)
PY
log "R2EXT_DONE — $(cost)(Pod を止める)"
