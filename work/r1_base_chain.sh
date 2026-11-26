#!/bin/zsh
# R1 の T1/T2 提出(f5rep 27k)を box と同じ物差しで Mac で測る(2026-09-30、ユーザーの指示)。
#   box は R1 の提出物を測れない(baseline の重みを HF から消した)ので、R2 の判定の基準点を Mac で作る:
#   1) l90b: 112 タスクのうち 76 は l90r(09/29、同じ seed 200〜・2 本・300 step・同じ提出サーバ)で測り済み → 写して残り 36 だけ
#      (LIBERO-90 の曲線「R1 提出 → r2no90 → r2main 18k → 36k」の最初の点。records/2026-09-30/l90_diag.md)
#   2) t2b / t1b(補助の物差し、box の s75 と同じ 40 タスク × 4 本): 最後の「r2eb を出すか R1 のままか」を同じ物差しで比べる
#   サーバは提出物そのもの(work/f5rep27000_srv/policy_server.py、公式の受け渡し方式)。Mac(MPS)と box(CUDA)はビット一致しない。
#   nohup zsh work/r1_base_chain.sh >> work/logs/r1_base_chain.log 2>&1 &
set -uo pipefail; setopt nullglob
cd ~/dev/PARC2026_pre
say() { echo "$(date '+%m/%d %H:%M') $*"; }
KIT=$HOME/dev/PARC2026_pre; LP=$HOME/dev/LIBERO-plus; SRV=work/f5rep27000_srv; PORT=8460; name=f5rep27000
export MUJOCO_GL=glfw PYTHONPATH="$LP:$KIT" PARC_LIBERO="$LP" MPLBACKEND=Agg PYTHONUNBUFFERED=1
export MAGICK_HOME=${MAGICK_HOME:-/opt/homebrew}   # 動きぶれ(l90b の 4 タスク)
busy() { ps -axo command | grep -E "collect_dp[o].py|policy_serve[r].py|oft_server_a[b].py" > /dev/null; }
while busy; do say "待機: 他の評価が走っている"; sleep 300; done
mkdir -p work/t1csv work/eval_l90b/$name work/eval_t2b/$name work/eval_t1b/$name
# l90r の 76 タスクを写す(同じ条件。移さずに写す)
n0=0; for f in work/eval_l90r/$name/*.npz; do [ -e work/eval_l90b/$name/${f:t} ] || { cp "$f" work/eval_l90b/$name/; n0=$((n0+1)); }; done
say "l90r から写した: $n0 ファイル"

say "サーバ起動(${SRV}、port ${PORT})"
oft/venv/bin/python $SRV/policy_server.py --port $PORT > work/logs/srv_r1base_$name.log 2>&1 &
SP=$!
for i in $(seq 1 120); do curl -s -o /dev/null http://127.0.0.1:$PORT/health && break; grep -q Traceback work/logs/srv_r1base_$name.log && break; sleep 5; done
curl -s -o /dev/null http://127.0.0.1:$PORT/health || { say "★ サーバ起動失敗"; tail -5 work/logs/srv_r1base_$name.log; kill $SP; exit 1; }
trap 'kill $SP 2>/dev/null' EXIT

cnt() { local a; a=($1/*.npz); echo ${#a}; }   # ★ ls $out/*.npz は 0 件のとき(nullglob)今のディレクトリを数える
run() {  # run <物差し> <taskfile> <tc> <本数/タスク>
  local r=$1 tf=work/evalcfg/$2 tc=work/evalcfg/$3 ne=$4 out=work/eval_$1/$name nt
  nt=$(grep -c . $tf)
  [ -f $out/DONE ] && { say "$r は済み"; return 0; }
  say "== $r 評価開始($nt タスク × $ne 本、済み $(cnt $out))"
  # ★ 09/30: 解決できないタスク(t2b の物体配置の移動型 1 つ)があっても評価器を止めない(box の t12_eval と同じ)
  env PARC_POLICY_URL="http://127.0.0.1:$PORT" PARC_POLICY_PROTO=official PARC_EVAL=1 PARC_SEED0=200 PARC_TASKS_LENIENT=1 \
      PARC_TC=$tc PARC_TASKS=$tf PARC_OUT=$out PARC_MODEL_PATH="$SRV/model_weights/policy" \
      $( [ $r = l90b ] && echo PARC_T1_TASKS_CSV=work/t1csv/l90b_$name.csv ) \
      ./venv/bin/python work/collect_dpo.py $ne $nt > work/logs/eval_${r}_$name.log 2>&1
  local rc=$? n; n=$(cnt $out)
  # ★ rc=0 でも欠けることがある。件数で判定
  if [ "$rc" -eq 0 ] && [ "$n" -eq "$nt" ]; then touch $out/DONE; say "$r 完了($n/$nt タスク)"
  else say "★ $r が欠けた(rc=$rc npz=$n/$nt)"; tail -5 work/logs/eval_${r}_$name.log; fi
  ./venv/bin/python - $out <<'PY'
import glob, json, sys, collections, numpy as np
c = collections.defaultdict(lambda: [0, 0, 0, 0])
for f in glob.glob(sys.argv[1] + "/*.npz"):
    m = json.loads(str(np.load(f, allow_pickle=True)["meta"]))
    for e in m["episodes"]:
        b = c[m["category"]]; b[0] += 1
        ok = bool(e.get("success")) and not e.get("collided"); b[1] += ok
        b[2] += bool(e.get("collided")); b[3] += (not ok) and (not e.get("collided")) and e.get("steps", 0) >= 300
tot = [sum(v[i] for v in c.values()) for i in range(4)]
print("| カテゴリ | 本数 | 成功 | 衝突 | 時間切れ |"); print("|---|---|---|---|---|")
for k in sorted(c): print(f"| {k} | {c[k][0]} | {c[k][1]} | {c[k][2]} | {c[k][3]} |")
print(f"| 計 | {tot[0]} | {tot[1]} ({100*tot[1]/max(tot[0],1):.1f}%) | {tot[2]} | {tot[3]} |")
PY
}
run l90b l90b_tasks.txt tc_l90.json 2
run t2b t2b_tasks.txt tc.json 4
run t1b t1b_tasks.txt tc.json 4
say "R1_BASE_DONE"
