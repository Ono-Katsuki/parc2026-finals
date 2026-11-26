#!/bin/bash
# 10/09 夕 余り予算で T1 に LIBERO-90 を足せるか(ユーザーの指示)。
#   根拠: 本番 T1 0.557 に対し手元 t1r の R1 は 89%。T2 は本番 = 成功率(16/34 = 0.471)で採点ログから LIBERO-90 は 0〜1 課題。T1 の差は LIBERO-90 の可能性。
#   過去: r2main(L90 25%・18k)で l90b 8.5→13.5%(照明 0/30・背景 3/32)、r2no90 との比較で t1r は削れない(307=307)。量が足りていなかった。
#   レッグ r2l90t1: R1 から 18k(lr 5e-5 = r2t1sel と同じ、T1 を守る側)、群は 2 つ:
#     l90 50%  LIBERO-90 の人手再生のうち T1 の摂動(照明・背景)と素(HF_DATA2_USER pool_l90_replay の light/table/tb/無印)
#     own 50%  R1 自身の成功(HF_DATA2_USER pool_mac_t12、全カテゴリ)= R1 の動きの錨
#   物差しの id(t1r・t1b・l90b・t2・t2b・t2colB)と同じものは両群から除く(同基タスク×同カテゴリは使ってよい方針)。
#   物差し: t1r(90×4)と l90bT1(l90b の照明・背景 31 課題 × 4)を、同じ Pod の R1 と対応で。
#   開始: r2t3f の学習が終わる(または止める)まで待つ。T3 評価レーンは $W/L90_PLAN がある間は並列 2 に抑える。
#     setsid nohup bash /workspace/w/kit/oft_gpu/pod1009/rp_l90_1009.sh > /workspace/w/run_l90.log 2>&1 < /dev/null &
set -uo pipefail
W=/workspace/w; KIT=$W/kit; LP=$W/LIBERO-plus; TOK=/workspace/tok; VENDOR=$KIT/finals_sub/vendor; P=/workspace/p
VE=$W/venv_eval; PYE=$VE/bin/python; PY=$W/venv/bin/python; E=$W/eval; LEG=r2l90t1; D=$W/data_$LEG; R2=$W/pools_l90
STEPS=${L90_STEPS:-18000}; SAVE=${L90_SAVE:-4500}
export HF_HOME=/workspace/hf HF_HUB_CACHE=/workspace/hf HOME=${HOME:-/root} HF_HUB_ENABLE_HF_TRANSFER=0
log() { echo "$(date '+%m/%d %H:%M') $*"; }
touch "$W/L90_PLAN"; mkdir -p "$W/logs" "$R2" "$E"

log "l1) 材料を取る(学習中でも回せる、GPU を使わない)"
HF_TOKEN=$(cat "$TOK/data2") "$PY" - "$R2" <<'PY' || { log "★ 取得失敗"; exit 1; }
import os, re, sys
from concurrent.futures import ThreadPoolExecutor
from huggingface_hub import HfApi, hf_hub_download
a = HfApi(token=os.environ["HF_TOKEN"]); R = "HF_DATA2_USER/parc2026-data2"; out = sys.argv[1]
want = []
for f in a.list_repo_tree(R, path_in_repo="pool_l90_replay", repo_type="dataset"):
    n = f.path.split("/")[-1]; base = n.split("__")[0]
    if not re.search(r"_(view|noise|initstate)_\d", base): want.append(f.path)   # 照明・背景・素だけ
want += [f.path for f in a.list_repo_tree(R, path_in_repo="pool_mac_t12", repo_type="dataset") if f.path.endswith(".npz")]
def get(p):
    for _ in range(4):
        try:
            hf_hub_download(R, p, repo_type="dataset", local_dir=out, token=os.environ["HF_TOKEN"]); return 1
        except Exception:
            pass
    return 0
with ThreadPoolExecutor(16) as ex: ok = sum(ex.map(get, want))
print(f"  取得 {ok} / {len(want)}", flush=True); raise SystemExit(0 if ok == len(want) else 1)
PY

log "l2) 配合(物差しの id を除く)"
rm -rf "$D"; mkdir -p "$D/l90" "$D/own"
"$PY" - "$R2" "$D" "$KIT/work/evalcfg" <<'PY' || { log "★ 配合失敗"; exit 1; }
import os, sys, json, glob, zipfile, numpy as np
src, d, cfg = sys.argv[1:4]
ids = set()
for t in ("t1_ruler_tasks.txt", "t1b_tasks.txt", "l90b_tasks.txt", "t2_tasks.txt", "t2b_tasks.txt", "t2colB_tasks.txt", "l90r_tasks.txt"):
    p = f"{cfg}/{t}"
    if os.path.exists(p): ids |= {l.strip() for l in open(p) if l.strip()}
def hit(name):
    b = name.split("__")[0]
    return b in ids or (len(b) >= 100 and any(i.startswith(b) for i in ids))
os.environ["LC_ALL"] = "C.UTF-8"
nx = {}; steps = {}
for g, pool in (("l90", "pool_l90_replay"), ("own", "pool_mac_t12")):
    nx[g] = 0; steps[g] = 0
    for f in sorted(glob.glob(f"{src}/{pool}/*.npz")):
        n = os.path.basename(f)
        if hit(n): nx[g] += 1; continue
        os.symlink(f, f"{d}/{g}/{pool}__{n}")
        with zipfile.ZipFile(f) as z:
            m = json.loads(str(np.load(z.open("meta.npy"), allow_pickle=True)))
        steps[g] += sum(int(e.get("steps", 0)) for e in m["episodes"] if e.get("success", True))
# 50/50: 多い方を間引く(stride)。少ない方は 1
lo = min(steps.values()); g = {k: max(1, round(v / lo)) for k, v in steps.items()}
json.dump(g, open(f"{d}/GROUPS.json", "w"))
for k in steps:
    print(f"  {k}: {len(os.listdir(f'{d}/{k}'))} ファイル(物差し除外 {nx[k]})・step 計 {steps[k]:,} → stride {g[k]} ≈ {steps[k] // g[k]:,} フレーム", flush=True)
PY
echo "{}" > "$W/task_meta_$LEG.json"

log "l3) r2t3f の学習の終わりを待つ(止めるなら学習のプロセスを kill)"
while pgrep -f "runs/r2t3f_s0" > /dev/null; do sleep 60; done
sleep 30
log "  GPU 空き $(nvidia-smi --query-gpu=memory.free --format=csv,noheader)"

log "l4) 学習 $LEG(R1 から $STEPS、$SAVE ごとに katsukiono)"
export HF_MODELS=katsukiono/parc2026-box HF_MODELS_TOKEN=$(cat "$TOK/main")
PARC_OFT_MODEL="$W/oft_model" PARC_MAX_STEPS=250 PARC_MAX_STEPS_REL=1.5 PARC_CHUNK_STRIDE=1 PYTHONPATH="$KIT/oft" \
  PARC_CKPT_HOOK="$KIT/oft_gpu/ckpt_push.sh" PARC_CKPT_KEEP="9000" PARC_P="$P" PYBOOT="$PY" \
  "$PY" "$KIT/oft/train_oft_sft.py" --save-opt --model "$W/model_r1base" --vendor "$VENDOR" --data "$D" --loader "$KIT/work" \
    --meta "$W/task_meta_$LEG.json" --out "$W/runs/${LEG}_s0" --steps "$STEPS" --save-every "$SAVE" \
    --batch 4 --accum 16 --lr 5e-5 --seed 0 > "$W/logs/train_$LEG.log" 2>&1
rc=$?; log "学習の終わり rc=$rc"; grep -E "GROUPS|n_main|★" "$W/logs/train_$LEG.log" | head -5
CK=$W/runs/${LEG}_s0/ckpt_$STEPS
[ -d "$CK" ] || { log "★ 最終 ckpt が無い"; rm -f "$W/L90_PLAN"; exit 1; }
HF_TOKEN=$(cat "$TOK/main") /workspace/vb/bin/python - "$CK" "$LEG" "$STEPS" <<'PY' || log "★ 最終 ckpt の退避失敗(ローカルに残す)"
import os, sys
from huggingface_hub import HfApi
HfApi(token=os.environ["HF_TOKEN"]).upload_folder(folder_path=sys.argv[1], path_in_repo=f"adapters/{sys.argv[2]}_s0/ckpt_{sys.argv[3]}",
    repo_id="katsukiono/parc2026-box", repo_type="dataset", commit_message="pod 10/09 r2l90t1")
print("  最終 ckpt を HF へ", flush=True)
PY
rm -f "$W/L90_PLAN"

log "l5) 評価(rp_eval_1009.sh の焼き・t12 を借りる): R1 → 18k → 9k、t1r と l90bT1"
for c in 18000 9000; do
  m=$W/model_l90_$c; [ -f "$m/.complete" ] && continue
  ad=$W/runs/${LEG}_s0/ckpt_$c
  for _f in "$ad"/*__*_checkpoint.pt; do [ -e "$_f" ] && mv "$_f" "$(dirname "$_f")/$(basename "$_f" | sed 's/__/--/')"; done
  "$PY" "$KIT/oft_gpu/soup_from_adapters.py" --base "$W/model_r1base" --a "$ad" --b "$ad" --vendor "$VENDOR" --out "$m" > "$W/logs/bake_l90_$c.log" 2>&1 \
    && touch "$m/.complete" || log "★ $c の焼き失敗"
done
# t12/push は rp_eval_1009.sh の定義をそのまま使う(e4 より前 = 準備と関数だけ。済みの段は素通り)
n=$(grep -n '^log "e4)' "$KIT/oft_gpu/pod1009/rp_eval_1009.sh" | cut -d: -f1)
head -n $((n - 1)) "$KIT/oft_gpu/pod1009/rp_eval_1009.sh" > "$W/eval_funcs.sh"
sed -i 's#PARC_TC="$KIT/work/evalcfg/tc.json"#PARC_TC="${T12_TC:-$KIT/work/evalcfg/tc.json}"#' "$W/eval_funcs.sh"
grep -q 'T12_TC' "$W/eval_funcs.sh" || { log "★ t12 の tc 差し替えに失敗"; exit 1; }
source "$W/eval_funcs.sh"
# LIBERO-90 の変種(box_chain s01 と同じ写し方)
for _d in "bddl_files/libero_90x:bddl_files/libero_90x" "init_files/libero_90x:init_files/libero_90x" "init_files_newobj/libero_90x:init_files/libero_newobj/libero_90x"; do
  mkdir -p "$LP/libero/libero/${_d#*:}" && cp -R "$KIT/work/l90x_assets/${_d%%:*}/." "$LP/libero/libero/${_d#*:}/"
done
log "  LIBERO-90 の変種 $(ls "$LP/libero/libero/bddl_files/libero_90x" | wc -l) bddl"
free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1); par=$(( (free - 4000) / 17000 )); [ $par -gt 4 ] && par=4; [ $par -lt 1 ] && par=1
log "  並列 $par"
for ruler in l90bT1 t1r; do
  tf=$([ $ruler = t1r ] && echo t1_ruler_tasks.txt || echo l90bT1_tasks.txt)
  tc=$([ $ruler = t1r ] && echo tc.json || echo tc_l90.json)
  T12_TC=$KIT/work/evalcfg/$tc t12 r1_$ruler "$W/model_r1base" $tf $par
  for c in 18000 9000; do [ -f "$W/model_l90_$c/.complete" ] && T12_TC=$KIT/work/evalcfg/$tc t12 l90_${c}_$ruler "$W/model_l90_$c" $tf $par; done
done
log "L90_DONE"
