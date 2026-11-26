#!/bin/bash
# ★ 10/07 T3 向けの汎化レッグ r2t3x(ユーザーの指示)。
#   R2 の T3 は「既知タスクの組み合わせ・未知ドメイン・新しい指示の組み合わせ」(特定のタスクに依存しないモデル)なので、例題の暗記
#   (R1 の T3 特化は例題 79/100・公式 0.000・T3 ベンチ 0/68)ではなく、既知タスクの幅・摂動の組み合わせ・言葉で汎化を狙う。R1 から 18k(ユーザーの指示、lr 5e-5・batch 4×16、4.5k ごとに保存)。
#   群と目標の割合(stride は各群の成功エピソードの step 合計から自動で決める、全体 約 115 万サンプル = 18k × 64。R1 の自己データ(OFT 産)は 8 の倍数・π 産は 10 の倍数の stride(実行チャンクの境界に揃える)):
#     l90 33%  LIBERO-90 の人手デモ再生(pool_l90_replay・_ol・_ris・pool_shift_l90)
#     combo 20% 摂動の組み合わせ(照明/背景 × カメラ × RIS × ノイズ)の人手再生(10/07 Mac で作成、HF_DATA2_USER の pool_combo_l90・pool_combo_lp)
#     own 22%  R1 自身の成功例(pool_mac_t12・_rb・_deep)
#     lph 10%  LIBERO-plus の人手デモ再生(pool_hrep_lp・_ol・_ris・pool_shift_lp)
#     langv 5% LIBERO-plus の言葉の変種(Language Instructions)の人手再生(10/07 Mac、HF_DATA2_USER の pool_lang_lp。ユーザーの指示)
#     lang 7%  籠の言葉の手本(pool_lang_swap)
#     r1data 3% R1 の元データ(pool_pi05 の 3 ファイルに 1 つ)
#   組み合わせが来ない(HF_DATA2_USER に combo_1007_DONE が無い)まま 40 分待ったら、組み合わせ抜きで組む(その分は l90 へ)。
#   ラストランの学習レーン(r2tsel2 → r2tmargin)が終わってから始める。box_chain は使わない。最終 ckpt は HF HF_MODELS_USER adapters/r2t3x_s0/ckpt_18000。
#   使い方(box): setsid nohup bash ~/launch_r2t3x.sh >> ~/data/parc/r2t3x_launch.log 2>&1 < /dev/null &
set -u
P=$HOME/data/parc; ST=$P/stamps; KIT=/work/kit; R2=$P/pools_r2_23781978d5; D=/work/data_r2t3x; OUT=/work/runs/r2t3x_s0; CB=/work/pool_combo
say() { echo "$(date '+%m/%d %H:%M') [r2t3x] $*"; }
trainer_running() { for p in /proc/[0-9]*; do a=$(tr '\0' ' ' < $p/cmdline 2>/dev/null); case "$a" in *python*train_oft_sft.py*) return 0;; esac; done; return 1; }
combo_ready() { HF_TOKEN=$(cat $P/.hf_token_data2) python3 - <<'PY'
import os, sys
from huggingface_hub import HfApi
fs = HfApi(token=os.environ["HF_TOKEN"]).list_repo_files("HF_DATA2_USER/parc2026-data2", repo_type="dataset")
sys.exit(0 if "combo_1007_DONE.txt" in fs else 1)
PY
}
say "ラストランの学習レーン(r2tmargin の学習と写し)の終わりを待つ"
until [ -f "$ST/s20_r2tmargin_0" ] && [ -s "$P/adapters/r2tmargin_s0/adapter_model.safetensors" ] && ! trainer_running; do sleep 60; done
say "r2tmargin の学習済みを確認 → 組み合わせを待つ(最大 40 分)"
w=0; until combo_ready || [ $w -ge 40 ]; do sleep 60; w=$((w + 1)); done
USE_COMBO=0
if combo_ready; then
  HF_TOKEN=$(cat $P/.hf_token_data2) python3 - "$CB" <<'PY' && USE_COMBO=1
import os, sys
from huggingface_hub import snapshot_download
snapshot_download("HF_DATA2_USER/parc2026-data2", repo_type="dataset", token=os.environ["HF_TOKEN"],
                  allow_patterns=["pool_combo_l90/*", "pool_combo_lp/*", "pool_lang_lp/*"], local_dir=sys.argv[1], max_workers=16)
PY
  say "組み合わせ: l90 $(ls $CB/pool_combo_l90 2>/dev/null | wc -l)・lp $(ls $CB/pool_combo_lp 2>/dev/null | wc -l)・言葉の変種 $(ls $CB/pool_lang_lp 2>/dev/null | wc -l) ファイル(USE_COMBO=$USE_COMBO)"
else
  say "★ 組み合わせが来ない → 組み合わせ抜きで組む"
fi
for p in pool_mac_t12 pool_mac_t12_rb pool_l90_replay pool_l90_replay_ol pool_l90_ris pool_shift_l90 pool_hrep_lp pool_hrep_ol pool_hrep_ris pool_shift_lp pool_lang_swap pool_pi05; do
  [ -d "$R2/$p" ] || { say "★ $p が無い → 止める"; exit 1; }
done
[ -f /work/model_r1base/.complete ] || { say "★ /work/model_r1base が無い → 止める"; exit 1; }
rm -rf "$D"; mkdir -p "$D"/{own,l90,lph,lang,r1data}
lk() { local g=$1 src=$2 f; for f in "$src"/*.npz; do case $f in *.objpos.npz) continue;; esac; [ -e "$f" ] && ln -s "$f" "$D/$g/$(basename "$src")__$(basename "$f")"; done; }
for p in pool_mac_t12 pool_mac_t12_rb pool_mac_t12_deep; do [ -d "$R2/$p" ] && lk own "$R2/$p"; done
for p in pool_l90_replay pool_l90_replay_ol pool_l90_ris pool_shift_l90; do lk l90 "$R2/$p"; done
for p in pool_hrep_lp pool_hrep_ol pool_hrep_ris pool_shift_lp; do lk lph "$R2/$p"; done
lk lang "$R2/pool_lang_swap"
i=0; for f in "$R2/pool_pi05"/*.npz; do i=$((i + 1)); [ $((i % 3)) = 0 ] || continue; ln -s "$f" "$D/r1data/$(basename "$f")"; done
if [ $USE_COMBO = 1 ]; then mkdir -p "$D/combo"; for p in pool_combo_l90 pool_combo_lp; do [ -d "$CB/$p" ] && lk combo "$CB/$p"; done; fi
if [ $USE_COMBO = 1 ] && [ -d "$CB/pool_lang_lp" ]; then mkdir -p "$D/langv"; lk langv "$CB/pool_lang_lp"; fi
# 群ごとの stride = 成功エピソードの step 合計 / 目標サンプル数(最低 1)
$HOME/venv_parc/bin/python - "$D" "$USE_COMBO" <<'PY' || { say "★ GROUPS の計算に失敗"; exit 1; }
import json, os, sys, glob, zipfile, numpy as np
d, use_combo = sys.argv[1], sys.argv[2] == "1"
tot = 18000 * 64
MULT = {"own": 8, "r1data": 10}   # 方策が作ったデータはチャンクの境界(OFT 8 / π 10)に揃える。人手の再生は 1 刻みでよい
frac = {"l90": 0.33, "combo": 0.20, "own": 0.22, "lph": 0.10, "lang": 0.07, "langv": 0.05, "r1data": 0.03}
if not use_combo:
    frac["l90"] += frac.pop("combo")
if not glob.glob(f"{d}/langv/*.npz"):
    frac["lph"] += frac.pop("langv")
g = {}
for k, fr in frac.items():
    steps = 0
    for f in glob.glob(f"{d}/{k}/*.npz"):
        try:
            with zipfile.ZipFile(f) as z:
                m = json.loads(str(np.load(z.open("meta.npy"), allow_pickle=True)))
        except Exception:
            continue
        steps += sum(int(e.get("steps", 0)) for e in m["episodes"] if e.get("success", True))
    raw = steps / (fr * tot); m = MULT.get(k, 1)
    g[k] = max(m, m * round(raw / m))
    print(f"  {k:7s} step 計 {steps:9,d} → stride {g[k]:2d} ≈ {steps / g[k] / 1000:6.1f}k サンプル(目標 {fr:.0%})", flush=True)
json.dump(g, open(f"{d}/GROUPS.json", "w"))
print("GROUPS", g)
PY
echo '{}' > /work/task_meta_r2t3x.json
say "配合: $(for g in own l90 combo lph lang langv r1data; do [ -d $D/$g ] && printf '%s %s・' $g $(ls $D/$g | wc -l); done)ファイル / GROUPS $(cat $D/GROUPS.json)"
export HF_MODELS=HF_MODELS_USER/parc2026-models PARC_P=$P PYBOOT=$(command -v python3)
export HF_MODELS_TOKEN=$(cat $P/.hf_token_models)
say "学習を始める(R1 から 18k、4.5k ごとに保存)"
cd /work && PYTHONPATH=$KIT/oft PARC_OFT_MODEL=/work/oft_model PARC_CHUNK_STRIDE=8 PARC_MAX_STEPS=250 PARC_MAX_STEPS_REL=1.5 \
  PARC_CKPT_HOOK=$KIT/oft_gpu/ckpt_push.sh PARC_CKPT_KEEP=18000 ROOT=/work \
  $HOME/venv_parc/bin/python $KIT/oft/train_oft_sft.py --save-opt --model /work/model_r1base --vendor $KIT/finals_sub/vendor \
    --data "$D" --loader $KIT/work --meta /work/task_meta_r2t3x.json --out "$OUT" --steps 18000 --save-every 4500 \
    --batch 4 --accum 16 --lr 5e-5 --seed 0 >> $P/train_r2t3x_s0.log 2>&1
rc=$?
say "学習の終わり rc=$rc"
[ -d "$OUT/ckpt_18000" ] || { say "★ ckpt_18000 が無い"; exit 1; }
# 最終 ckpt は ckpt_push.sh が触らない(step == n)ので、n を大きく渡して上げる。optimizer.pt(2GB)は上げない
mkdir -p /work/r2t3x_opt && mv "$OUT/ckpt_18000/optimizer.pt" /work/r2t3x_opt/ 2>/dev/null
bash $KIT/oft_gpu/ckpt_push.sh "$OUT/ckpt_18000" 18000 99999 && say "ckpt_18000 を HF へ(adapters/r2t3x_s0/ckpt_18000、途中 4.5k/9k/13.5k はフックが上げ済み)"
flock /work/.push.lock parc-home-sync data-push >> $HOME/push_r2t3x.log 2>&1; say "data-push rc=$?"
say "R2T3X_DONE"
