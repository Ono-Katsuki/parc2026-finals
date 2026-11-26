#!/bin/bash
# ★ 11/02 R3 の最後の box: T3(r3t3m2)の配合に深さの 3 周目(pool_t3g1101_d9a/b)を足して学習を続ける。記録 records/2026-10-30/r3x.md「11/02 最後の箱」。
#   学習レーンは GROUPS.json があれば配合を作り直さない → 新しい配合を別の置き場に作り、学習を止めている間に差し替える。
#   T2(r3t2m3)と T3 は止める合図 /work/.save_now を共有 → 両方止まるので両方起こし直す(環境変数は /work/lane_env_1102.json = 00:45 の起動と同じ、
#   総 step は T2 140000・T3 130000 のまま。再開点の総 step と同じなので学習率の予定は変わらない)。
#   (1) R3T3M_MIX=<新> r3t3m_data.sh(読めない・300 超・失敗・衝突・真っ黒を除く)(2) d9 の手本を ×D9_BOOST(既定 2、同じ npz への symlink を増やす = 学習器はその本数だけ並べる)
#   (3) 合図 → 2 本の再開点を確かめる(4) 配合を差し替える(古いのは .old)(5) 2 本を起こし直し、再開を確かめる
#   usage: setsid nohup bash ~/r3x/t3_remix_relaunch.sh >> ~/data/parc/t3_remix.log 2>&1 < /dev/null &
set -uo pipefail
P=$HOME/data/parc; NEW=/work/mix_r3_r3t3m2.new; CUR=/work/mix_r3_r3t3m2; K=${D9_BOOST:-2}
say() { echo "$(date -u '+%m/%d %H:%M:%S') t3_remix: $*"; }
[ -s /work/lane_env_1102.json ] || { say "★ /work/lane_env_1102.json が無い"; exit 1; }
[ -f /work/.save_now ] && { say "★ /work/.save_now が既にある → 止める"; exit 1; }
say "(1) 新しい配合 $NEW"
R3T3M_MIX=$NEW bash ~/r3x/r3t3m_data.sh 2>&1 | grep -v Fetching | tail -12
[ -s "$NEW/GROUPS.json" ] || { say "★ 配合ができていない"; exit 1; }
n9=0; for f in "$NEW"/t3grid/pool_t3g1101_d9[ab]__*.npz; do [ -e "$f" ] || continue; n9=$((n9 + 1))
  for k in $(seq 2 "$K"); do ln -s "$(readlink "$f")" "$NEW/t3grid/dup${k}__$(basename "$f")"; done; done
say "(2) d9 の手本 $n9 本 × $K(全 $(ls "$NEW/t3grid" | wc -l) 本、前の配合 $(ls "$CUR/t3grid" | wc -l) 本)"
[ "$n9" -gt 0 ] || { say "★ d9 の手本が 0 本 → 起こし直さない"; exit 1; }
say "(3) 合図 → 2 本の再開点"
before() { grep -a -c "再開点 step=" "$P/r3_train_$1.log"; }
b2=$(before r3t2m3); b3=$(before r3t3m2); touch /work/.save_now
for _ in $(seq 1 60); do sleep 10; [ "$(before r3t2m3)" -gt "$b2" ] && [ "$(before r3t3m2)" -gt "$b3" ] && break; done
for _ in $(seq 1 30); do pgrep -f "train_sft_pi05_fast.py .*--out /work/pi/runs/pi_r3t(2m3|3m2)" > /dev/null || break; sleep 5; done
rm -f /work/.save_now
for t in r3t2m3 r3t3m2; do say "  $t: $(grep -a "再開点 step=" "$P/r3_train_$t.log" | tail -1 | cut -c1-90)"; done
if ps -eo cmd | grep -v grep | grep -q -E "train_sft_pi05_fast.py .*--out /work/pi/runs/pi_r3t(2m3|3m2)"; then say "★ 学習がまだ止まっていない → 起こし直さない(合図は消した)"; exit 1; fi
say "(4) 配合を差し替える"
rm -rf "$CUR.old"; mv "$CUR" "$CUR.old" && mv "$NEW" "$CUR" || { say "★ 差し替えに失敗"; exit 1; }
say "(5) 起こし直す"
RELAUNCH_TAGS=${RELAUNCH_TAGS:-r3t2m3 r3t3m2} "$HOME/venv_parc/bin/python" - <<'PY'
import json, os, subprocess
P = os.path.expanduser("~/data/parc"); envs = json.load(open("/work/lane_env_1102.json"))
want = os.environ.get("RELAUNCH_TAGS", "r3t2m3 r3t3m2").split()   # ★ 11/02 05 時 ユーザーの指示→ T3 だけ起こし直す
for tag, steps in (("r3t2m3", "140000"), ("r3t3m2", "130000")):
    if tag not in want:
        print(f"  {tag}: 起こし直さない(RELAUNCH_TAGS)"); continue
    env = dict(envs[tag]); env["R3_STEPS"] = steps; env["PARC_RESUME_NEW_STEPS"] = "1"
    p = subprocess.Popen(["bash", "/work/kit/oft_gpu/r3_pi_v2.sh"], cwd="/work", env=env, stdout=open(f"{P}/r3_lane_{tag}_train.log", "ab"),
                         stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
    print(f"  {tag}: レーン pid {p.pid}・R3_STEPS {steps}")
PY
sleep 240
for t in ${RELAUNCH_TAGS:-r3t2m3 r3t3m2}; do say "  $t: $(tail -c 3000 "$P/r3_train_$t.log" | tr '\r' '\n' | grep -a -E "resume-dir|^\[sft\]" | tail -2 | tr '\n' ' ' | cut -c1-220)"; done
say "T3_REMIX_DONE"
