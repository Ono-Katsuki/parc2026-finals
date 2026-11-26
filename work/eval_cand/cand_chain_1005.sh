#!/bin/zsh
# 10/05 T2 の候補の測り直し(ユーザーの指示)。
#   開発用の物差しで少し高かった候補は、その物差しで選ばれたので同じ数字では決めない(選抜の偏り)。
#   (1) t2f = t2 の同じ 40 タスク × 4 本を、まだ使っていない初期配置(PARC_INIT_OFF=4)で。R1 と候補を同じ Mac・同じ seed 200〜で対応比較
#   (2) l90b = LIBERO-90 112 タスク × 2 本(R1 の work/eval_l90b/f5rep27000 と同じ条件、seed 200〜・init 0〜)
#   候補: soup = R1 × r2t2c 18k(半々)/ soupa1 = R1 × RIS だけ 36k(半々、R1 期の soupa1 と同じ)/ t2c18k = r2t2c 18k 単体
#   重み平均はサーバ起動時にメモリ上で作る(work/soup_srv/policy_server.py、PARC_SOUP_SPEC / PARC_SOUP_HEADS)。R1 は提出サーバそのもの。
#   nohup zsh work/eval_cand/cand_chain_1005.sh >> work/logs/cand_chain_1005.log 2>&1 &
set -uo pipefail; setopt nullglob
cd ~/dev/PARC2026_pre
say() { echo "$(date '+%m/%d %H:%M') $*"; }
W=$HOME/dev/PARC2026_pre/work; PORT=8021
export MUJOCO_GL=glfw PYTHONPATH="$HOME/dev/LIBERO-plus:$HOME/dev/PARC2026_pre" PARC_LIBERO="$HOME/dev/LIBERO-plus" MPLBACKEND=Agg PYTHONUNBUFFERED=1
export MAGICK_HOME=${MAGICK_HOME:-/opt/homebrew}   # l90b の動きぶれ 4 タスク
R1A=$W/adapters/f5rep/ckpt_27000; T2C=$W/adapters/r2t2c/ckpt_18000; RIS=$W/adapters/risonly/ckpt_36000; R1H=$W/f5rep27000_srv/model_weights
spec()  { case $1 in r1) echo "";; soup) echo "$R1A:-0.5,$T2C:0.5";; soupa1) echo "$R1A:-0.5,$RIS:0.5";; t2c18k) echo "$R1A:-1.0,$T2C:1.0";; esac; }
heads() { case $1 in r1) echo "";; soup) echo "$R1H:0.5,$T2C:0.5";; soupa1) echo "$R1H:0.5,$RIS:0.5";; t2c18k) echo "$T2C:1.0";; esac; }
cnt() { local a; a=($1/*.npz); echo ${#a}; }
SP=""
srv_up() {   # srv_up <モデル>
  [ -n "$SP" ] && { kill $SP 2>/dev/null; sleep 5; }
  if [ "$1" = r1 ]; then
    oft/venv/bin/python work/f5rep27000_srv/policy_server.py --port $PORT > work/logs/srv_cand_$1.log 2>&1 &
  else
    env PARC_SOUP_SPEC="$(spec $1)" PARC_SOUP_HEADS="$(heads $1)" oft/venv/bin/python work/soup_srv/policy_server.py --port $PORT > work/logs/srv_cand_$1.log 2>&1 &
  fi
  SP=$!
  for i in $(seq 1 180); do curl -s -o /dev/null http://127.0.0.1:$PORT/health && break; grep -q Traceback work/logs/srv_cand_$1.log && break; sleep 5; done
  curl -s -o /dev/null http://127.0.0.1:$PORT/health || { say "★ $1 のサーバが起きない: $(tail -3 work/logs/srv_cand_$1.log)"; return 1; }
  if [ "$1" != r1 ]; then
    local n; n=$(grep -c "\[soup\]" work/logs/srv_cand_$1.log)
    [ "$n" -ge 3 ] || { say "★ $1 の重み平均の適用ログが足りない($n)"; return 1; }
    grep "\[soup\]" work/logs/srv_cand_$1.log | cut -c1-160
  fi
  say "$1 のサーバ起動(port $PORT)"
}
ev() {   # ev <モデル> <t2f|l90b>
  local m=$1 r=$2 tf tc ne off out nt
  case $r in
    t2f)  tf=work/evalcfg/t2_tasks.txt;   tc=work/evalcfg/tc.json;     ne=4; off=4 ;;
    l90b) tf=work/evalcfg/l90b_tasks.txt; tc=work/evalcfg/tc_l90.json; ne=2; off=0 ;;
  esac
  out=work/eval_cand/${m}_$r; nt=$(grep -c . $tf); mkdir -p $out
  [ -f $out/DONE ] && { say "$m $r は済み"; return 0; }
  say "== $m $r 開始($nt タスク × $ne 本、初期配置 $off〜、済み $(cnt $out))"
  env PARC_POLICY_URL=http://127.0.0.1:$PORT PARC_POLICY_PROTO=official PARC_EVAL=1 PARC_SEED0=200 PARC_INIT_OFF=$off PARC_TASKS_LENIENT=1 \
      PARC_TC=$tc PARC_TASKS=$tf PARC_OUT=$out PARC_MODEL_PATH=$R1H/policy PARC_T1_TASKS_CSV=work/t1csv/cand_${m}_$r.csv \
      ./venv/bin/python work/collect_dpo.py $ne $nt > work/logs/cand_${m}_$r.log 2>&1
  local rc=$? n; n=$(cnt $out)
  if [ "$rc" -eq 0 ] && [ "$n" -ge $((nt - 1)) ]; then touch $out/DONE; say "$m $r 完了($n/$nt タスク): $(grep '完了:' work/logs/cand_${m}_$r.log | tail -1)"
  else say "★ $m $r が欠けた(rc=$rc npz=$n/$nt)"; tail -3 work/logs/cand_${m}_$r.log; fi
}
trap '[ -n "$SP" ] && kill $SP 2>/dev/null' EXIT
for m in r1 soup soupa1 t2c18k; do srv_up $m || continue; ev $m t2f; done
for m in soup soupa1 t2c18k; do srv_up $m || continue; ev $m l90b; done
say "CAND_DONE"
