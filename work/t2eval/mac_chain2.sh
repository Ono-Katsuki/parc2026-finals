#!/bin/zsh
# ★ 11/02 夜 mac_chain.sh の差し替え: Mac のディスクが足りない(空き 11GB・スワップ 10GB)ので、組み立て直しを「80k の重みの expert をその場で書き換え」に。
#   (0) 80k(res_r3t2m3c80000)の測り終わりを待つ → policy_80k を policy_cur に改名(以後このファイルを書き換えて使い回す。80k は HF の zip にある)
#   (1) 順に: HF pi/r3/r3t2m4/expert_<step>(1.39GB)を取る → patch_expert_inplace.py(expert 以外の一致・書き換え後の全 digest の一致を確かめる)
#       → mac_memg.sh → 80k と対で比べる(pair_compare.py、compare.txt に足す)
#   usage: nohup zsh work/t2eval/mac_chain2.sh 41000 30750 20500 > work/t2eval/mac_chain2.log 2>&1 &
set -uo pipefail; setopt nullglob
cd ~/dev/PARC2026_pre
R=work/t2eval; PY=./venv/bin/python
say() { echo "$(date -u '+%m/%d %H:%M:%S') mac_chain2: $*"; }
say "待つ: 80k の memG"
until [ -f $R/res_r3t2m3c80000/DONE ]; do
  pgrep -f "mac_memg.sh r3t2m3c80000" > /dev/null || { [ -f $R/res_r3t2m3c80000/DONE ] || { say "★ 80k の評価が DONE なしで終わった → 止める"; exit 1; }; }
  sleep 60
done
sleep 20   # サーバの終わりを待つ(読み込み中のファイルを書き換えない)
pgrep -f "policy_server.py --port 8475" > /dev/null && { say "★ 80k のサーバがまだ動いている → 止める"; exit 1; }
[ -d $R/policy_80k ] && mv $R/policy_80k $R/policy_cur
[ -f $R/policy_cur/model.safetensors ] || { say "★ $R/policy_cur が無い"; exit 1; }
for step in "$@"; do
  name=r3t2m4c$step; [ -f $R/res_$name/DONE ] && { say "$name は測り済み"; continue; }
  say "待つ: HF expert_$step"
  for i in $(seq 1 240); do
    HF_TOKEN=$(tr -d '\n' < ~/.hf_token_models) $PY - $step <<'PY' && break
import os, sys
from huggingface_hub import HfApi
fs = HfApi(token=os.environ["HF_TOKEN"]).list_repo_files("HF_MODELS_USER/parc2026-models", repo_type="dataset")
sys.exit(0 if f"pi/r3/r3t2m4/expert_{sys.argv[1]}/MANIFEST.json" in fs else 1)
PY
    sleep 60
  done
  say "取る expert_$step"
  rm -rf $R/exp_dl
  HF_TOKEN=$(tr -d '\n' < ~/.hf_token_models) $PY - $step $R/exp_dl <<'PY' || { say "★ expert_$step を取れない → 飛ばす"; continue; }
import os, sys
from huggingface_hub import snapshot_download
s, d = sys.argv[1], sys.argv[2]
snapshot_download("HF_MODELS_USER/parc2026-models", repo_type="dataset", allow_patterns=[f"pi/r3/r3t2m4/expert_{s}/*"], local_dir=d, token=os.environ["HF_TOKEN"])
print("ok", sorted(os.listdir(f"{d}/pi/r3/r3t2m4/expert_{s}")))
PY
  say "書き換える policy_cur ← expert_$step"
  $PY $R/patch_expert_inplace.py $R/policy_cur $R/exp_dl/pi/r3/r3t2m4/expert_$step 2>&1 | tail -3
  ok=$?; rm -rf $R/exp_dl
  grep -q "r3t2m4/ckpt_$step\|r3t2m4/checkpoint" $R/policy_cur/CURRENT 2>/dev/null || { say "★ 書き換えの確かめが通らない(CURRENT = $(cat $R/policy_cur/CURRENT 2>/dev/null))→ 止める"; exit 1; }
  zsh $R/mac_memg.sh $name $R/policy_cur > $R/memg_$name.log 2>&1
  tail -2 $R/memg_$name.log
  if [ -f $R/res_$name/DONE ] && [ -f $R/res_r3t2m3c80000/DONE ]; then
    say "対の比べ $name vs 80k"
    { echo "== $name vs 80k(Mac memG)"; $PY oft_gpu/pair_compare.py $R/res_$name $R/res_r3t2m3c80000 $R/r3t2m3_memE.txt --names ${step},80k 2>&1 | tail -5; } | tee -a $R/compare.txt
  fi
done
say "MAC_CHAIN2_DONE"
