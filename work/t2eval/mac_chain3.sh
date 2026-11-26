#!/bin/zsh
# ★ 11/02 20:0x mac_chain2 の差し替え。最終 ckpt(41000)は expert を F32 で保存し、提出 zip(slim)はモデルで BF16 の 127 個だけ BF16・F32 の 82 個は F32 のまま
#   → 80k(全部 BF16)の土台を書き換えても提出版と同じにならない。最終は提出 zip そのものから重みを取り出して測る。
#   (0) 80k の memG の終わりを待つ
#   (1) HF の提出 zip pi/r3/r3t2m4/sub_t2_r3t2m4c41000_G.zip を待つ → Mac の 80k の写し(policy_80k、原本は HF の zip)を消す
#       → zip_member_extract.py で model_weights/policy だけを範囲指定で取り出す(zip を置かない)→ policy_cur → memG → 80k と対で比べる
#   (2) 途中の ckpt(30750・20500): expert を取って policy_cur をその場で書き換え(F32 の欄は BF16 から上げる、値は同じ)→ memG → 比べる
#   usage: nohup zsh work/t2eval/mac_chain3.sh > work/t2eval/mac_chain3.log 2>&1 &
set -uo pipefail; setopt nullglob
cd ~/dev/PARC2026_pre
R=work/t2eval; PY=./venv/bin/python; Z=pi/r3/r3t2m4/sub_t2_r3t2m4c41000_G.zip
say() { echo "$(date -u '+%m/%d %H:%M:%S') mac_chain3: $*"; }
hf_has() { HF_TOKEN=$(tr -d '\n' < ~/.hf_token_models) $PY -c "
import os, sys
from huggingface_hub import HfApi
fs = HfApi(token=os.environ['HF_TOKEN']).list_repo_files('HF_MODELS_USER/parc2026-models', repo_type='dataset')
sys.exit(0 if sys.argv[1] in fs else 1)" "$1" 2>/dev/null; }
compare() {  # compare <名前> <step>
  [ -f $R/res_$1/DONE ] && [ -f $R/res_r3t2m3c80000/DONE ] || return 0
  { echo "== $1 vs 80k(Mac memG)"; $PY oft_gpu/pair_compare.py $R/res_$1 $R/res_r3t2m3c80000 $R/r3t2m3_memE.txt --names $2,80k 2>&1 | tail -5; } | tee -a $R/compare.txt
}
say "待つ: 80k の memG"
until [ -f $R/res_r3t2m3c80000/DONE ]; do
  pgrep -f "mac_memg.sh r3t2m3c80000" > /dev/null || { [ -f $R/res_r3t2m3c80000/DONE ] || { say "★ 80k の評価が DONE なしで終わった → 止める"; exit 1; }; }
  sleep 60
done
sleep 20
pgrep -f "policy_server.py --port 8475" > /dev/null && { say "★ 80k のサーバがまだ動いている → 止める"; exit 1; }
say "80k: $(tail -1 $R/memg_r3t2m3c80000.log)"
# (1) 最終 = 提出 zip
if [ ! -f $R/res_r3t2m4c41000/DONE ]; then
  say "待つ: HF $Z"
  for i in $(seq 1 120); do hf_has $Z && break; sleep 60; done
  hf_has $Z || { say "★ 2 時間待っても zip が無い → 止める"; exit 1; }
  rm -rf $R/policy_80k && say "Mac の 80k の写しを消した(原本は HF pi/r3/r3t2m3/sub_t2_r3t2m3c80000_G.zip)"
  say "zip から policy を取り出す"
  $PY $R/zip_member_extract.py $Z $R/policy_cur || { say "★ 取り出しに失敗 → 止める"; exit 1; }
  zsh $R/mac_memg.sh r3t2m4c41000 $R/policy_cur > $R/memg_r3t2m4c41000.log 2>&1
  tail -1 $R/memg_r3t2m4c41000.log
  compare r3t2m4c41000 41000
fi
# (2) 途中の ckpt
for step in 30750 20500; do
  name=r3t2m4c$step; [ -f $R/res_$name/DONE ] && { say "$name は測り済み"; continue; }
  hf_has pi/r3/r3t2m4/expert_$step/MANIFEST.json || { say "★ expert_$step が HF に無い → 飛ばす"; continue; }
  say "取る expert_$step"
  rm -rf $R/exp_dl
  HF_TOKEN=$(tr -d '\n' < ~/.hf_token_models) $PY - $step $R/exp_dl <<'PY' || { say "★ expert_$step を取れない → 飛ばす"; continue; }
import os, sys
from huggingface_hub import snapshot_download
s, d = sys.argv[1], sys.argv[2]
snapshot_download("HF_MODELS_USER/parc2026-models", repo_type="dataset", allow_patterns=[f"pi/r3/r3t2m4/expert_{s}/*"], local_dir=d, token=os.environ["HF_TOKEN"])
PY
  $PY $R/patch_expert_inplace.py $R/policy_cur $R/exp_dl/pi/r3/r3t2m4/expert_$step 2>&1 | tail -2
  rm -rf $R/exp_dl
  grep -q "r3t2m4/ckpt_$step" $R/policy_cur/CURRENT 2>/dev/null || { say "★ 書き換えの確かめが通らない(CURRENT = $(cat $R/policy_cur/CURRENT 2>/dev/null))→ 止める"; exit 1; }
  zsh $R/mac_memg.sh $name $R/policy_cur > $R/memg_$name.log 2>&1
  tail -1 $R/memg_$name.log
  compare $name $step
done
say "MAC_CHAIN3_DONE"
