#!/bin/bash
# 10/07 夜 T3 パイロット r2t3p(ユーザーの指示)。
#   rp_r2ext.sh(r2tsel2 → r2t1sel)の終わりを待って同じ Pod で。R1 から 10k(5k ごとに保存)、r2laux と同じ物の位置の補助(0.1・問い 0.3)。
#   群: own(R1 の成功例、stride 8、注釈つき)・t3(先生 x の新しい組み合わせ pool_t3x2 + T3 ベンチ課題 pool_t3b + 見た目の変種 pool_t3v、離すまで、stride 2)・
#       combo(組み合わせ摂動の人手再生、stride 6)・langv(言葉の変種の人手再生、stride 6)・r1data(pool_pi05 の 3 つに 1 つ、stride 10)
#   成果は katsukiono/parc2026-box adapters/r2t3p_pod/ckpt_N(AdamW は最終だけ)。終了印 T3P_DONE(run_t3p.log)
set -uo pipefail
W=/workspace/w; KIT=$W/kit; VB=/workspace/vb; PY=$W/venv/bin/python; TOK=/workspace/tok; VENDOR=$KIT/finals_sub/vendor
export HF_HOME=/workspace/hf HF_HUB_CACHE=/workspace/hf
log() { echo "$(date '+%m/%d %H:%M') $*"; }
T0=$(date +%s); cost() { echo "経過 $(( ($(date +%s) - T0) / 60 )) 分"; }
STEPS=${T3P_STEPS:-10000}; SAVE=${T3P_SAVE:-5000}
log "0) rp_r2ext.sh の終わりを待つ"
while pgrep -f rp_r2ext.sh > /dev/null; do sleep 60; done
log "  rp_r2ext.sh 終了: $(grep -a 'R2EXT_DONE\|★' $W/run.log | tail -1)"

log "0b) 見た目の変種 pool_t3v(Mac で作成中)が HF_DATA2_USER に上がるのを待つ(22:40 まで。来なければ抜きで)"
until HF_TOKEN=$(cat $TOK/data2) "$VB/bin/python" -c "
import os, sys
from huggingface_hub import HfApi
sys.exit(0 if 'pool_t3v' in {f.path for f in HfApi(token=os.environ['HF_TOKEN']).list_repo_tree('HF_DATA2_USER/parc2026-data2', repo_type='dataset')} else 1)" \
  || [ "$(date -u +%H%M)" -ge 1340 ]; do sleep 120; done
log "1) T3 のプールを HF_DATA2_USER から(pool_t3x2・pool_t3b・組み合わせ・言葉の変種・R1 の例の物の位置の注釈)— $(cost)"
HF_TOKEN=$(cat $TOK/data2) "$VB/bin/python" - <<'PY' || { log "★ プールの取得失敗"; exit 1; }
import os
from huggingface_hub import HfApi, snapshot_download
api = HfApi(token=os.environ["HF_TOKEN"]); R = "HF_DATA2_USER/parc2026-data2"
top = {f.path for f in api.list_repo_tree(R, repo_type="dataset")}
want = [p for p in ("pool_t3x2", "pool_t3b", "pool_t3v", "pool_combo_l90", "pool_combo_lp", "pool_lang_lp",
                    "pool_mac_t12_objpos", "pool_mac_t12_rb_objpos", "pool_mac_t12_deep_objpos") if p in top]
print("  取る:", want, "/ 無い:", [p for p in ("pool_t3x2", "pool_t3b") if p not in top], flush=True)
snapshot_download(R, repo_type="dataset", token=os.environ["HF_TOKEN"], allow_patterns=[p + "/*" for p in want], local_dir="/workspace/w/t3pools", max_workers=16)
for p in want:
    hf = sum(1 for f in api.list_repo_tree(R, path_in_repo=p, repo_type="dataset") if f.path.endswith(".npz"))
    loc = len([f for f in os.listdir(f"/workspace/w/t3pools/{p}") if f.endswith(".npz")]) if os.path.isdir(f"/workspace/w/t3pools/{p}") else 0
    print(f"  {p}: HF {hf} / 取得 {loc} {'OK' if hf == loc else '★ 欠け'}", flush=True)
    if hf != loc: raise SystemExit(1)
PY

log "2) 配合 r2t3p — $(cost)"
R2=$W/pools; T3=$W/t3pools; dd=$W/data_r2t3p; export LC_ALL=C.UTF-8
rm -rf "$dd"; mkdir -p "$dd/own" "$dd/t3" "$dd/combo" "$dd/langv" "$dd/r1data"
n_own=0; n_ann=0
for p_ in pool_mac_t12 pool_mac_t12_rb pool_mac_t12_deep; do
  for f_ in "$R2/$p_"/*.npz; do
    case $f_ in *.objpos.npz) continue;; esac
    b=$(basename "$f_" .npz); ln -s "$f_" "$dd/own/${p_}__$b.npz"; n_own=$((n_own + 1))
    sc_="$T3/${p_}_objpos/$b.objpos.npz"   # 物の位置の注釈(annotate_replay、HF_DATA2_USER の <pool>_objpos)を同じ名前で隣に
    [ -s "$sc_" ] && { ln -s "$sc_" "$dd/own/${p_}__$b.objpos.npz"; n_ann=$((n_ann + 1)); }
  done
done
n_t3=0; for p_ in pool_t3x2 pool_t3b pool_t3v; do [ -d "$T3/$p_" ] || continue; for f_ in "$T3/$p_"/*.npz; do ln -s "$f_" "$dd/t3/${p_}__$(basename "$f_")"; n_t3=$((n_t3 + 1)); done; done
n_cb=0; for p_ in pool_combo_l90 pool_combo_lp; do [ -d "$T3/$p_" ] || continue; for f_ in "$T3/$p_"/*.npz; do ln -s "$f_" "$dd/combo/${p_}__$(basename "$f_")"; n_cb=$((n_cb + 1)); done; done
n_lv=0; [ -d "$T3/pool_lang_lp" ] && for f_ in "$T3/pool_lang_lp"/*.npz; do ln -s "$f_" "$dd/langv/$(basename "$f_")"; n_lv=$((n_lv + 1)); done
n_r1=0; i_=0; for f_ in "$R2/pool_pi05"/*.npz; do i_=$((i_ + 1)); [ $((i_ % 3)) = 0 ] || continue; ln -s "$f_" "$dd/r1data/$(basename "$f_")"; n_r1=$((n_r1 + 1)); done
unset LC_ALL
[ "$n_t3" -gt 0 ] || { log "★ T3 の手本が 0 本"; exit 1; }
[ "$n_ann" -gt 2000 ] || { log "★ 物の位置の注釈が $n_ann 本しか結べない(補助課題が効かない)"; exit 1; }
echo '{"own": 8, "t3": 2, "combo": 6, "langv": 6, "r1data": 10}' > "$dd/GROUPS.json"; echo "{}" > "$W/task_meta_r2t3p.json"
log "  own $n_own(注釈 $n_ann)・t3 $n_t3・combo $n_cb・langv $n_lv・r1data $n_r1"

log "3) 学習 r2t3p(R1 から ${STEPS} step、${SAVE} ごと、補助 0.1・問い 0.3)— $(cost)"
PARC_OFT_MODEL="$W/oft_model" PARC_MAX_STEPS=250 PARC_MAX_STEPS_REL=1.5 PARC_CHUNK_STRIDE=8 PYTHONPATH="$KIT/oft" \
  "$PY" "$KIT/oft/train_oft_sft.py" --model "$W/model_r1base" --vendor "$VENDOR" --data "$dd" --loader "$KIT/work" \
  --meta "$W/task_meta_r2t3p.json" --out "$W/runs/r2t3p_s0" --steps "$STEPS" --save-every "$SAVE" \
  --batch 4 --accum 16 --lr 5e-5 --seed 0 --save-opt --aux-weight 0.1 --aux-query-frac 0.3 > "$W/logs/train_r2t3p.log" 2>&1
rc=$?; log "学習の終わり rc=$rc — $(cost)"
[ $rc = 0 ] || { log "★ r2t3p の学習が落ちた"; tail -5 "$W/logs/train_r2t3p.log"; exit 1; }

log "4) HF へ(katsukiono adapters/r2t3p_pod/ckpt_N)"
HF_TOKEN=$(cat $TOK/main) "$VB/bin/python" - "$W/runs/r2t3p_s0" "$STEPS" <<'PY' || { log "★ 上げ失敗"; exit 1; }
import os, sys, glob
from huggingface_hub import HfApi
api = HfApi(token=os.environ["HF_TOKEN"]); R = "katsukiono/parc2026-box"; last = f"ckpt_{sys.argv[2]}"
for ck in sorted(glob.glob(sys.argv[1] + "/ckpt_*"), key=lambda p: int(p.rsplit("_", 1)[1])):
    dst = f"adapters/r2t3p_pod/{os.path.basename(ck)}"; ign = [] if ck.endswith(last) else ["optimizer.pt"]
    api.upload_folder(folder_path=ck, path_in_repo=dst, repo_id=R, repo_type="dataset", ignore_patterns=ign, commit_message=f"pod 10/07 {dst}")
    have = {f.path.rsplit("/", 1)[1] for f in api.list_repo_tree(R, path_in_repo=dst, repo_type="dataset")}
    loc = {f for f in os.listdir(ck) if not (ign and f == "optimizer.pt")}
    print(f"  {dst}: {'OK' if loc <= have else '★ 欠け ' + str(loc - have)}", flush=True)
    if not loc <= have: raise SystemExit(1)
PY
log "T3P_DONE — $(cost)"
