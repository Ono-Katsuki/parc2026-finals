#!/bin/zsh
# 2026-09-11 夜: 均等 π(work/sft_t3_bal、8,000 step、公式 6/100)を起点に、締切(9/17)まで Mac で継続学習をレグ単位で回す。
#   各レグ: 逆転プールをタスク均等 PER 本(レグごとに offset をずらして別の init)+ 順方向 10 本 → chain_pi_t3_legs.sh(STEPS step)
#           → 公式 4×25(毎レグ)/ ベンチ 34×2 と holdout 50×2(偶数レグと最終のみ)→ 前レグの checkpoint を削除(台帳)
#   起点: POLICY_INIT で前レグの checkpoint を明示(chain は評価後に policy symlink を v044 に戻すので symlink 頼みは不可)。
#   打ち切り: レグ 3 の公式成功が起点(6/100)以下なら止める。DEADLINE 以降は新しいレグを始めない。
#   使い方: nohup zsh work/run_pi_legs.sh > work/chain_legs.log 2>&1 &
set -uo pipefail
cd ~/dev/PARC2026_pre
say() { echo "$(date '+%m/%d %H:%M') $*"; }
LEGS=${LEGS:-9}; STEPS=${STEPS:-10000}; PER=${PER:-60}; BASE_OFFICIAL=${BASE_OFFICIAL:-6}
DEADLINE=${DEADLINE:-"2026-09-16 06:00"}          # これ以降は新レグを始めない(提出準備に 1 日残す)
prev_tag=${PREV_TAG:-bal}

say "起点チェーン(bal)の完了待ち"
while ! grep -q "PI_BAL_DONE" work/chain_bal.log 2>/dev/null; do sleep 120; done
while pgrep -f "eval_t3_policy[.]py|finals_pi/policy_server[.]py" > /dev/null; do sleep 60; done
say "起点: work/sft_t3_$prev_tag/checkpoint / 公式 $(grep -aE '★ 成功' work/eval_t3${prev_tag}_official.log | tail -1)"
[ -f work/sft_t3_bal/trained_params.partial.pt ] && { rm -f work/sft_t3_bal/trained_params.partial.pt; echo "$(date '+%Y-%m-%d %H:%M') rm work/sft_t3_bal/trained_params.partial.pt (2.8GB、checkpoint 保存済みの途中保存。派生物)" >> ~/deletion_ledger.txt; }

for k in $(seq 1 $LEGS); do
  if [ "$(date '+%Y-%m-%d %H:%M')" \> "$DEADLINE" ]; then say "DEADLINE $DEADLINE を過ぎたので新レグを始めない"; break; fi
  tag=bal_leg$k; data=work/pool_bal_mix_leg$k
  full=0; [ $((k % 2)) -eq 0 ] && full=1; [ "$k" -eq "$LEGS" ] && full=1
  say "=== レグ $k: データ(offset $((PER*k)))→ 学習 $STEPS step(起点 sft_t3_$prev_tag)→ 評価(公式$( [ $full = 1 ] && echo '+ベンチ+holdout')) ==="
  rm -rf "$data"; mkdir -p "$data/rev" "$data/fwd"
  ./venv/bin/python work/subsample_pool.py --src work/pool_t3_synth --out "$data/rev" --per-task $PER --offset $((PER*k))
  ./venv/bin/python work/subsample_pool.py --src work/pool_human_replay --out "$data/fwd" --per-task 10 --offset $((10*k))
  POLICY_INIT="work/sft_t3_$prev_tag/checkpoint" EVAL_BENCH=$full EVAL_HOLDOUT=$full \
  MINFILES=8 GATE_MAX=0.5 TAG=$tag DATA=$data STEPS=$STEPS \
    TRAINER=work/train_sft_pi05_fast.py EXTRA="--k-noise 8 --device mps" \
    zsh work/chain_pi_t3_legs.sh > work/chain_$tag.log 2>&1
  rc=$?
  off=$(grep -aE '★ 成功' work/eval_t3${tag}_official.log 2>/dev/null | tail -1)
  say "レグ $k 完了 rc=$rc 公式: ${off:-無し} / ベンチ: $(grep -aE '★ 成功' work/eval_t3${tag}_bench.log 2>/dev/null | tail -1) / sha: $(grep -a 'checkpoint sha256' work/chain_$tag.log | tail -1)"
  [ -d work/sft_t3_$tag/checkpoint ] || { say "★ レグ $k の checkpoint が無い。止める"; tail -5 work/chain_$tag.log; break; }
  rm -rf "$data"
  # 前レグの checkpoint と途中保存を消す(台帳)。新 checkpoint が存在し評価も済んだ後
  if [ -d work/sft_t3_$prev_tag/checkpoint ]; then
    psha=$(grep -a 'checkpoint sha256' work/chain_$prev_tag.log 2>/dev/null | tail -1 | awk '{print $3}')
    poff=$(grep -aE '★ 成功' work/eval_t3${prev_tag}_official.log 2>/dev/null | tail -1)
    rm -rf work/sft_t3_$prev_tag/checkpoint work/sft_t3_$prev_tag/trained_params.partial.pt
    echo "$(date '+%Y-%m-%d %H:%M') rm work/sft_t3_$prev_tag/checkpoint (+partial、約 12GB。π 継続学習の前レグ。sha ${psha:-?}、公式 ${poff:-?}。次レグ sft_t3_$tag に置換)" >> ~/deletion_ledger.txt
  fi
  prev_tag=$tag
  n=$(echo "${off:-}" | grep -oE '成功 [0-9]+' | awk '{print $2}')
  if [ "$k" -ge 3 ] && [ -n "${n:-}" ] && [ "$n" -le "$BASE_OFFICIAL" ]; then say "PI_LEGS_STOP レグ $k 公式 $n ≤ 起点 $BASE_OFFICIAL"; break; fi
done
say "PI_LEGS_DONE 最終: work/sft_t3_$prev_tag/checkpoint"
