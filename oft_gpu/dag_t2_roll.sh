#!/bin/bash
# ★ 11/01 T2 の DAgger の練習(T1 の dag_t1_roll.sh の T2 版。ユーザーの指示)。記録 records/2026-10-30/r3x.md。
#   r3t2m 200k(/work/pi/runs/pi_r3t2m/ckpt_200000 = r3t2m2 の出発点)を、採点と同じ条件(固定ノイズ PARC_GOLDEN=0 = memG・init 0・seed 42・1 本)で、
#   T2 の手本のある課題(r3gen/dgte_t2sm の選び出し)から物差し 400・穴・不可能族・tc.json に無い課題を除いた全部に当て、失敗を先生 v1 に渡す。
#   物差しの失敗だけを直すと物差しだけが学習側に寄る → 全課題を同じ扱いにする(T1 も全課題に当てた)。
#   順番: 物差しの直せる失敗(200k の memE・memG)と同じ基タスクの課題が先(pri)、残りは決まった乱数順(途中で切れても偏らない)。DAG_CHUNK 課題(既定 100)ずつの塊。
#   GPU: サーバ 1 本 10GB を DAG_PAR 本(既定 2)まで。1 本ずつ、空きが DAG_GPU_MIB(既定 24000)以上になってから足す(後から空いた分も使う)。
#     2 本目からは門 ~/data/parc/dag_t2_more があるときだけ(T3 の学習を先に通す)。
#   先生: 塊の収集が終わるごとに、その塊の直せる失敗を job にし(~/data/parc/dag_t2q、セッションをまたいで残る)、先生 v1 を DAG_TS 本(既定 3、
#     dag_tchr.sh と同じ引数)で job の順に 1 つずつ → r3gen/dagt2_tchr_roll。後で dag_fill_chain.sh(元の記録 dir = r3gen/dagt2_roll)。
#   DAG_UNTIL(epoch 秒)を過ぎたら新しい塊を始めない。先生は DAG_TUNTIL(既定 DAG_UNTIL + 40 分)を過ぎたら新しい job を始めない(残りは次のセッション)。
#   出力: ~/data/parc/r3gen/dagt2_roll(collect_dpo の形。成功も失敗も)。済んだ課題は飛ばす(meta の task_id で数える = 110 字で切れた名前も正しく)。
#   usage: DAG_UNTIL=$(date -d '21:20' +%s) setsid nohup bash ~/r3x/dag_t2_roll.sh >> ~/data/parc/dag_t2_roll.log 2>&1 < /dev/null &
set -uo pipefail
P=$HOME/data/parc; K=/work/kit; PY=$HOME/venv_pi/bin/python; PYC=$HOME/venv_parc/bin/python
CK=${DAG_CKPT:-/work/pi/runs/pi_r3t2m/ckpt_200000}; MID=${DAG_MODEL_ID:-r3t2mc200000_G}
OUT=$P/r3gen/dagt2_roll; TO=$P/r3gen/dagt2_tchr_roll; Q=$P/dag_t2q; W=/work/dag_t2
NEED=${DAG_GPU_MIB:-24000}; PAR=${DAG_PAR:-2}; PORT0=${DAG_PORT0:-8490}; CH=${DAG_CHUNK:-100}; TS=${DAG_TS:-3}
UNTIL=${DAG_UNTIL:-9999999999}; TUNTIL=${DAG_TUNTIL:-$((UNTIL + 2400))}
say() { echo "$(date '+%m/%d %H:%M') dag_t2_roll: $*"; }
gpu_free() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -dc 0-9; }
export ROOT=/work HF_HOME=/work/hf HF_HUB_CACHE=/work/hf MUJOCO_GL=egl PYOPENGL_PLATFORM=egl MUJOCO_EGL_DEVICE_ID=0 MPLBACKEND=Agg PYTHONUNBUFFERED=1 \
       PYTHONPATH=/work/LIBERO-plus:$K PARC_LIBERO=/work/LIBERO-plus
[ -d "$CK" ] && [ -f "$K/finals_pi/policy_server.py" ] || { say "★ $CK か $K/finals_pi/policy_server.py が無い"; exit 1; }
rm -rf "$W"; mkdir -p "$OUT" "$TO" "$Q" "$W/chunks"
say "一覧を作る(ckpt $CK、締め切り $(date -u -d @"$UNTIL" '+%m/%d %H:%M UTC'))"
# --- 一覧: 塊 $W/chunks/c<番号>.txt。収集済みで先生に渡っていない失敗は job_a<時刻>.txt に ---
# ★ 11/03 Pod 用: 候補の置き場(DAG_CAND、既定 dgte_t2sm)と物差しの一覧(DAG_RULER、既定 r3t2m_memE.txt)を変えられる
"$PYC" - "$P" "$W" "$Q" "$CH" "${DAG_CAND:-dgte_t2sm}" "${DAG_RULER:-r3t2m_memE.txt}" <<'PY'
import glob, json, os, random, re, sys, time
import numpy as np
P, W, Q, CH = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
CAND, RULER = sys.argv[5], sys.argv[6]
def meta(f):
    try:
        return json.loads(str(np.load(f, allow_pickle=True)["meta"]))
    except Exception:
        return None
uns = [l.strip() for l in open("/work/kit/work/evalcfg/unsolvable_base.txt") if l.strip()]
holes = {l.strip() for l in open(P + "/r3holes_T2.txt") if l.strip()}
ruler = {l.strip() for l in open(P + "/" + RULER) if l.strip()}
tc = json.load(open("/work/kit/work/evalcfg/tc.json")); known = {t["name"] for L in tc.values() for t in L}
bad = lambda t: t in holes or any(t.startswith(u) for u in uns)
base = lambda t: re.sub(r"_(view_|level\d|add_\d|initstate_|noise_|light_|table_|moved|sample\d).*$", "", t)
cand = {m["task_id"] for m in map(meta, glob.glob(P + "/r3gen/" + CAND + "/*.npz")) if m}
fails = {}   # 収集済みの失敗(先生に渡す候補)
have = set()
for m in map(meta, glob.glob(P + "/r3gen/dagt2_roll/*.npz")):
    if not m:
        continue
    have.add(m["task_id"])
    if not all(e.get("success") for e in m.get("episodes", [])) and not bad(m["task_id"]):
        fails[m["task_id"]] = 1
fb = set()   # 物差しの直せる失敗の基タスク
for d in ("r3_r3t2mc200000_memE", "r3_r3t2mc200000_memG"):
    for m in map(meta, glob.glob(f"{P}/results/{d}/*.npz")):
        if m and not all(e.get("success") for e in m.get("episodes", [])) and not bad(m["task_id"]):
            fb.add(base(m["task_id"]))
todo = sorted(t for t in cand - ruler - have if not bad(t) and t in known)
pri = [t for t in todo if base(t) in fb]; rest = [t for t in todo if base(t) not in fb]
random.Random(0).shuffle(pri); random.Random(1).shuffle(rest)
L = pri + rest
for i in range(0, len(L), CH):
    open(f"{W}/chunks/c{i // CH:04d}.txt", "w").write("\n".join(L[i:i + CH]) + "\n")
done = set()   # 先生に渡した課題(未完の job も数える: feeder が .done の無い job から続ける)
for j in glob.glob(Q + "/job_*.txt"):
    done |= {l.strip() for l in open(j) if l.strip()}
left = sorted(set(fails) - done)
if left:
    open(f"{Q}/job_a{time.strftime('%m%d%H%M')}.txt", "w").write("\n".join(left) + "\n")
print(f"  候補 {len(cand)}・物差し {len(ruler & cand)}・済み {len(have)}・不可能族/穴 {sum(bad(t) for t in cand)}・tc.json に無い {len(cand - known)}"
      f" → 残り {len(todo)}(pri {len(pri)}・rest {len(rest)}、塊 {(len(L) + CH - 1) // CH})・先生の積み残し {len(left)}")
PY
# --- 収集の組(サーバ 1 本 + collect_dpo 1 本)。塊を mkdir で取り合う ---
worker() {
  local k=$1 port=$((PORT0 + $1)) srv="" sd=$W/srv_$1 c f lk t0
  while [ "$(date +%s)" -lt "$UNTIL" ]; do
    c=""
    for f in "$W"/chunks/c*.txt; do [ -e "$f" ] || continue; mkdir "${f%.txt}.claim" 2>/dev/null && { c=$f; break; }; done
    [ -n "$c" ] || { say "w$k: 塊が尽きた"; break; }
    if [ -z "$srv" ]; then   # GPU の空きを待って 1 本ずつ起こす(順番は flock、起動して載るまで次を測らない)
      # ★ 2 本目からは門 $P/dag_t2_more を待つ(T3 の学習 r3t3m2 が GPU を取ってから開ける。launch_r3t3m2.sh が置く)
      [ "$k" = 0 ] || until [ -e "$P/dag_t2_more" ] || [ "$(date +%s)" -ge "$UNTIL" ]; do sleep 60; done
      exec {lk}>"$W/gpu.lock"; flock "$lk"
      until [ "$(gpu_free)" -ge "$NEED" ] || [ "$(date +%s)" -ge "$UNTIL" ]; do sleep 60; done
      [ "$(date +%s)" -lt "$UNTIL" ] || { flock -u "$lk"; break; }
      rm -rf "$sd"; mkdir -p "$sd/model_weights"
      cp "$K/finals_pi/policy_server.py" "$sd/"; ln -s "$K/finals_pi/vendor" "$sd/vendor"; ln -s "$CK" "$sd/model_weights/policy"
      ln -s "$K/finals_pi/model_weights/hf_cache" "$sd/model_weights/hf_cache"
      # ★ 採点と同じく env なし + 固定ノイズ(memG と同じ PARC_GOLDEN=0)
      ( cd "$sd" && exec env -i HOME="$HOME" PATH=/usr/bin:/bin PARC_GOLDEN=0 OMP_NUM_THREADS=${OMP_NUM_THREADS:-2} MKL_NUM_THREADS=${OMP_NUM_THREADS:-2} "$PY" policy_server.py --port "$port" ) > "$P/dag_t2_srv_$k.log" 2>&1 & srv=$!
      local ok=0
      for _ in $(seq 1 120); do curl -s -o /dev/null "http://127.0.0.1:$port/health" && { ok=1; break; }; grep -q Traceback "$P/dag_t2_srv_$k.log" && break; sleep 5; done
      sleep 20; flock -u "$lk"
      [ "$ok" = 1 ] || { say "★ w$k: サーバが起動しない: $(tail -2 "$P/dag_t2_srv_$k.log" | tr '\n' ' ')"; kill "$srv" 2>/dev/null; srv=""; rmdir "${c%.txt}.claim"; break; }
      say "w$k: サーバ :$port(GPU の空き $(gpu_free) MiB)"
    fi
    t0=$(date +%s)
    env PARC_EVAL=1 PARC_REC_JOINT=1 PARC_POLICY_URL="http://127.0.0.1:$port" PARC_POLICY_PROTO=official PARC_SEED0=42 PARC_INIT_OFF=0 \
        PARC_TASKS_LENIENT=1 PARC_TASKS_ORDER=file PARC_TC="$K/work/evalcfg/tc.json" PARC_TASKS="$c" PARC_OUT="$OUT" \
        PARC_MODEL_PATH="$CK" PARC_MODEL_ID="$MID" PARC_T1_TASKS_CSV="$W/t1csv_$k.csv" \
        "$PY" "$K/work/collect_dpo.py" 1 "$(grep -c . "$c")" >> "$P/dag_t2_col_$k.log" 2>&1
    # この塊の失敗(不可能族・穴を除く)→ job
    "$PYC" - "$OUT" "$c" "$t0" "$Q/job_$(basename "$c" .txt)_$(date +%m%d%H%M).txt" "$P" <<'PY'
import glob, json, os, sys
import numpy as np
out, c, t0, job, P = sys.argv[1], sys.argv[2], float(sys.argv[3]), sys.argv[4], sys.argv[5]
want = {l.strip() for l in open(c) if l.strip()}
uns = [l.strip() for l in open("/work/kit/work/evalcfg/unsolvable_base.txt") if l.strip()]
holes = {l.strip() for l in open(P + "/r3holes_T2.txt") if l.strip()}
s = n = 0; fx = set()
for f in glob.glob(out + "/*.npz"):
    if os.path.getmtime(f) < t0 - 5:
        continue
    try:
        m = json.loads(str(np.load(f, allow_pickle=True)["meta"]))
    except Exception:
        continue
    t = m["task_id"]
    if t not in want:
        continue
    for e in m.get("episodes", []):
        n += 1; s += bool(e.get("success"))
        if not e.get("success") and t not in holes and not any(t.startswith(u) for u in uns):
            fx.add(t)
open(job + ".tmp", "w").write("".join(x + "\n" for x in sorted(fx))); os.rename(job + ".tmp", job)
print(f"成功 {s}/{n}(塊 {len(want)} 課題)・先生へ {len(fx)}")
PY
    say "w$k: $(basename "$c") おわり($(( ($(date +%s) - t0) / 60 )) 分)"
  done
  [ -n "$srv" ] && { kill "$srv" 2>/dev/null; wait "$srv" 2>/dev/null; }
  touch "$W/worker_$k.exit"; say "w$k: 抜けた"
}
# --- 先生: job を古い順に 1 つずつ(DAG_TS 本で分けて、全部終わってから次)---
feeder() {
  local j n i tp
  while :; do
    j=""
    for f in $(ls "$Q"/job_*.txt 2>/dev/null); do [ -e "${f%.txt}.done" ] || { j=$f; break; }; done
    if [ -z "$j" ]; then
      [ "$(ls "$W"/worker_*.exit 2>/dev/null | wc -l)" -ge "$PAR" ] && break
      sleep 60; continue
    fi
    [ "$(date +%s)" -lt "$TUNTIL" ] || { say "先生: 締め切り → 残りの job は次のセッションで"; break; }
    n=$(grep -c . "$j")
    if [ "$n" -gt 0 ]; then
      say "先生: $(basename "$j") $n 課題"
      tp=()
      for i in $(seq 0 $((TS - 1))); do
        ( cd "$K" && exec env PARC_FIN=/nonexistent_fin nice -n 10 "$PYC" work/teacher/teacher_v1.py --pool-dirs "$OUT" --tasks-file "$j" \
            --no-ruler-skip --prefix-img --allow-replay-mismatch --replay-tol 0.02 --per-base 1000 --min-bright 0 --backs 15,35,70 --out "$TO" \
            --workdir "/work/tv1_wd_dagt2r_$i" --shard "$i/$TS" ) >> "$P/r3tchr_dagt2_roll_$i.log" 2>&1 < /dev/null & tp+=($!)
      done
      for i in "${tp[@]}"; do wait "$i"; done
      say "先生: $(basename "$j") おわり(成功の手本 計 $(ls "$TO" | grep -c 'npz$') 本)"
    fi
    touch "${j%.txt}.done"
  done
  say "先生: おわり"
}
feeder & FP=$!
for k in $(seq 0 $((PAR - 1))); do worker "$k" & sleep 5; done
wait
say "DAG_T2_ROLL_DONE"
