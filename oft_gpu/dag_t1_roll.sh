#!/bin/bash
# ★ 11/01 T1 の DAgger の練習(ユーザーの指示)。記録 records/2026-10-30/r3x.md。
#   提出物 r3t1ms 14k(HF HF_MODELS_USER pi/r3/r3t1ms/sub_t1_r3t1msc14000_G.zip、sha256 73f0344e)を /work/sub_t1ms に展開したものを、
#   採点と同じ条件(env なしで起動 = 固定ノイズ・init 0・seed 42・1 本)で T1 の残りの課題に当て、失敗を先生 v1 に渡す。
#   init 0 にしたのは、T1 の最終評価が init 0・seed 42 で、r3t1m の手本もそこだけ(暗記)だから。memG(物差し 400)の失敗 37 は評価の記録から先に先生へ渡した。
#   一覧(~/data/parc): dag_t1_roll_pri.txt(memG で失敗の出た基タスクの残り 351)→ dag_t1_roll_rest.txt(1,330)。
#     どちらも物差し 400・T1 の穴 160(ラメキン・LR1/LR2 の籠 = 手本 0 本の不可能族)を除いたもの。
#   出力: ~/data/parc/r3gen/dagt1_roll(collect_dpo の形。成功も失敗も)。済んだ課題は飛ばす(続きから)。
#   一覧ごとに、失敗(不可能族を除く)へ先生 v1 を 3 本で当てる(出力 r3gen/dagt1_tchr_<一覧>、後で r3_build_fill.py で通しの手本へ)。
#   GPU: サーバ 1 本 10GB。DAG_PAR 本(既定 1)まで。始める前に DAG_GPU_MIB(既定 14000)の空きを待つ。
#   usage: setsid nohup bash ~/r3x/dag_t1_roll.sh >> ~/data/parc/dag_t1_roll.log 2>&1 < /dev/null &
set -uo pipefail
P=$HOME/data/parc; K=/work/kit; S=/work/sub_t1ms; PY=$HOME/venv_pi/bin/python; PYC=$HOME/venv_parc/bin/python
OUT=$P/r3gen/dagt1_roll; W=/work/dag_t1; NEED=${DAG_GPU_MIB:-14000}; PAR=${DAG_PAR:-1}; PORT0=${DAG_PORT0:-8480}
IMP='black_bowl_on_the_ramekin\|LIVING_ROOM_SCENE1_put_both_the_alphabet_soup_and_the_cream_cheese_box_in_the_basket\|LIVING_ROOM_SCENE2_put_both'
say() { echo "$(date '+%m/%d %H:%M') dag_t1_roll: $*"; }
gpu_free() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -dc 0-9; }
export ROOT=/work HF_HOME=/work/hf HF_HUB_CACHE=/work/hf MUJOCO_GL=egl PYOPENGL_PLATFORM=egl MUJOCO_EGL_DEVICE_ID=0 MPLBACKEND=Agg PYTHONUNBUFFERED=1 \
       PYTHONPATH=/work/LIBERO-plus:$K PARC_LIBERO=/work/LIBERO-plus
mkdir -p "$OUT" "$W"
say "待機: 提出物の展開(get_t1ms.log の GET_T1MS_DONE)"
until grep -q GET_T1MS_DONE "$P/get_t1ms.log" 2>/dev/null; do sleep 30; done
grep -q "sha256 73f0344e" "$P/get_t1ms.log" || { say "★ zip の sha256 が 73f0344e でない: $(grep sha256 "$P/get_t1ms.log")"; exit 1; }
[ -f "$S/policy_server.py" ] || { say "★ $S/policy_server.py が無い"; exit 1; }
for L in dag_t1_roll_pri dag_t1_roll_rest; do
  [ -s "$P/$L.txt" ] || { say "($L.txt が無い → 飛ばす)"; continue; }
  ls "$OUT" > "$W/have.txt"
  "$PYC" - "$P/$L.txt" "$W/have.txt" > "$W/todo_$L.txt" <<'PY'
import re, sys
have = {re.sub(r"_[0-9a-f]{8}\.npz$", "", f.strip()) for f in open(sys.argv[2]) if f.strip().endswith(".npz")}
for t in (l.strip() for l in open(sys.argv[1])):
    if t and t not in have: print(t)
PY
  n=$(grep -c . "$W/todo_$L.txt"); say "$L: 残り $n / $(grep -c . "$P/$L.txt")"
  if [ "$n" -gt 0 ]; then
    until [ "$(gpu_free)" -ge "$NEED" ]; do sleep 60; done
    rm -f "$W"/shard_${L}_*.txt; awk -v n="$PAR" -v d="$W/shard_${L}_" '{ print > (d (NR-1) % n ".txt") }' "$W/todo_$L.txt"
    srvs=(); pids=()
    for k in $(seq 0 $((PAR - 1))); do   # ★ 採点と同じく env なしで起動(固定ノイズは提出物の既定)
      ( cd "$S" && exec env -i HOME="$HOME" PATH=/usr/bin:/bin "$PY" policy_server.py --port $((PORT0 + k)) ) > "$P/dag_t1_srv_$k.log" 2>&1 & srvs+=($!)
    done
    for k in $(seq 0 $((PAR - 1))); do
      ok=0
      for _ in $(seq 1 120); do curl -s -o /dev/null "http://127.0.0.1:$((PORT0 + k))/health" && { ok=1; break; }; grep -q Traceback "$P/dag_t1_srv_$k.log" && break; sleep 5; done
      [ "$ok" = 1 ] || { say "★ サーバ $k が起動しない: $(tail -2 "$P/dag_t1_srv_$k.log" | tr '\n' ' ')"; continue; }
      [ -s "$W/shard_${L}_$k.txt" ] || continue
      env PARC_EVAL=1 PARC_REC_JOINT=1 PARC_POLICY_URL="http://127.0.0.1:$((PORT0 + k))" PARC_POLICY_PROTO=official PARC_SEED0=42 PARC_INIT_OFF=0 PARC_TASKS_LENIENT=1 \
          PARC_TC="$K/work/evalcfg/tc.json" PARC_TASKS="$W/shard_${L}_$k.txt" PARC_OUT="$OUT" PARC_MODEL_PATH="$S/model_weights/policy" PARC_MODEL_ID=sub_t1_r3t1msc14000_G_73f0344e \
          PARC_T1_TASKS_CSV="$W/t1csv_${L}_$k.csv" \
          "$PY" "$K/work/collect_dpo.py" 1 "$(grep -c . "$W/shard_${L}_$k.txt")" > "$P/dag_t1_col_${L}_$k.log" 2>&1 & pids+=($!)
    done
    for p in "${pids[@]}"; do wait "$p"; done
    for s in "${srvs[@]}"; do kill "$s" 2>/dev/null; wait "$s" 2>/dev/null; done
  fi
  # 失敗(不可能族を除く)→ 先生 v1(3 本、nice 10)
  "$PYC" - "$OUT" "$P/$L.txt" > "$W/fail_$L.txt" <<'PY'
import glob, json, sys, numpy as np
want = {l.strip() for l in open(sys.argv[2]) if l.strip()}
s = n = 0; fails = []
for f in glob.glob(sys.argv[1] + "/*.npz"):
    m = json.loads(str(np.load(f, allow_pickle=True)["meta"]))
    if m["task_id"] not in want: continue
    for e in m.get("episodes", []):
        n += 1; s += bool(e.get("success"))
        if not e.get("success"): fails.append(m["task_id"])
print("\n".join(sorted(set(fails))))
print(f"成功 {s}/{n}", file=sys.stderr)
PY
  grep -v "$IMP" "$W/fail_$L.txt" > "$W/fix_$L.txt"
  say "$L: $(grep -c . "$W/fail_$L.txt") 課題が失敗(不可能族を除き $(grep -c . "$W/fix_$L.txt"))→ 先生 v1"
  TO=$P/r3gen/dagt1_tchr_$L; mkdir -p "$TO"
  if [ -s "$W/fix_$L.txt" ]; then
    for i in 0 1 2; do
      ( cd "$K" && env PARC_FIN=/nonexistent_fin setsid nohup nice -n 10 "$PYC" work/teacher/teacher_v1.py --pool-dirs "$OUT" --tasks-file "$W/fix_$L.txt" \
          --no-ruler-skip --prefix-img --allow-replay-mismatch --replay-tol 0.02 --per-base 1000 --min-bright 0 --backs 15,35,70 --out "$TO" \
          --workdir "/work/tv1_wd_dagt1_${L}_$i" --shard "$i/3" > "$P/r3tchr_dagt1_${L}_$i.log" 2>&1 < /dev/null & ) > /dev/null 2>&1
    done
  fi
done
say "DAG_T1_ROLL_DONE"
