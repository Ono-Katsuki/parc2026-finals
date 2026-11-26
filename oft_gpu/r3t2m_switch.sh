#!/bin/bash
# ★ 10/31 r3t2m(π の T2 暗記)を平滑化した T2 の手本(r3gen/ppds11〜13_i0)へ切り替える。記録 records/2026-10-30/r3x.md。
#   r3t1ms 14k が事前の判定で採用(memG 363 vs 96k 351・得 18 失 6、両方成功の対で手先 jerk 2.04→1.67・関節 jerk 6.94→5.69、どちらも −18%)
#   → 事前に決めた「採用なら r3t2m も平滑化した手本へ」を、100k を待たずに今(約 53k)行う。
#   (平滑化した手本で学ぶ step が約 4.7 万多くなり、100k の評価で T2 の平滑化の効果がこのセッションのうちに読める)
#   手順: (1) 選び出し dgte_t2sm: 元の選び出し(--prefer tplcan_i0)と同じ優先順のまま、平滑化できた課題だけ平滑化版(ppds11〜13)に
#         (2) 配合を脇(/work/mix_r3_r3t2m_sm)で r3_pi.sh と同じ引数で作り、元の表とカテゴリごとの本数を突き合わせる(違えば学習に触らず止める)
#         (3) /work/.save_now → 学習器が再開点を書いて抜け(PARC_EXIT_AFTER_SAVE=1)、レーンが push して抜けるのを待つ
#         (4) 配合を差し替え(元は /work/mix_r3_r3t2m_orig) (5) 同じ環境(R3_GEN_POOLS だけ dgte_t2sm)で学習レーンを起こし直す
#   r3t1ms の学習器は別の合図(/work/.save_now_r3t1ms)で --resume-dir も無いので、/work/.save_now に反応しない。評価レーンには触らない。
#   usage: setsid nohup bash ~/r3x/r3t2m_switch.sh >> ~/data/parc/r3t2m_switch.log 2>&1 < /dev/null &
set -uo pipefail
P=$HOME/data/parc; TC=/work/kit/work/evalcfg/tc.json; T2CATS='Robot Initial States,Sensor Noise,Camera Viewpoints,Objects Layout'
MIX=/work/mix_r3_r3t2m; NEW=/work/mix_r3_r3t2m_sm; OLD=/work/mix_r3_r3t2m_orig; SEL=dgte_t2sm
say() { echo "$(date '+%m/%d %H:%M') r3t2m_switch: $*"; }
[ -e "$OLD" ] && { say "★ $OLD が既にある(切り替え済み?)→ 何もしない"; exit 1; }
[ -e /work/.save_now ] && { say "★ /work/.save_now が既にある → 何もしない"; exit 1; }
LP=""; TRP=""
for p in /proc/[0-9]*; do
  a=$(tr '\0' ' ' < "$p/cmdline" 2>/dev/null); i=${p#/proc/}
  case "$a" in
    "bash /work/kit/oft_gpu/r3_pi.sh"*)
      [ "$(ps -o pgid= -p "$i" 2>/dev/null | tr -d ' ')" = "$i" ] || continue   # レーン本体(組の頭)だけ。学習器を包む ( ) の写しは除く
      e=$(tr '\0' '\n' < "$p/environ" 2>/dev/null)
      echo "$e" | grep -qx 'LANE=train' && echo "$e" | grep -qx 'TAG=r3t2m' && LP=$i;;
    *"work/train_sft_pi05_fast.py"*"--data $MIX "*) TRP=$i;;
  esac
done
[ -n "$LP" ] && [ -n "$TRP" ] || { say "★ r3t2m の学習レーン($LP)/学習器($TRP)が見つからない → 何もしない"; exit 1; }
cp "/proc/$LP/environ" /work/trlane_env_r3t2m.bin; CWD=$(readlink "/proc/$LP/cwd")
say "学習レーン pid $LP(cwd $CWD)・学習器 pid $TRP"

# (1) 選び出し
"$HOME/venv_parc/bin/python" ~/r3x/r3_select_demos.py "$P" "$TC" --cats "$T2CATS" --out $SEL --prefer ppds11_i0,ppds12_i0,ppds13_i0,tplcan_i0 | tail -4
n=$(ls "$P/r3gen/$SEL" | grep -c '\.npz$'); n0=$(ls "$P/r3gen/dgte_t2sel" | grep -c '\.npz$')
[ "$n" -ge "$n0" ] || { say "★ $SEL が $n 本(元 $n0)→ 学習に触らず止める"; exit 1; }

# (2) 配合を脇で(r3_pi.sh の make_mix と同じ引数: R3_CAP 3000・jerk-drop 0・l90-share 0・ruler-init-min 0)
rm -rf "$NEW"
( cd /work/kit && "$HOME/venv_pi/bin/python" /work/kit/oft_gpu/make_mix.py --leg bal --cap 3000 --max-dup 1 --task-cap 0 --cats "$T2CATS" \
    --jerk-drop 0 --l90-share 0 --ruler-init-min 0 --sources "$P/r3gen/$SEL" --jerk-cache /work/pi/jerk_cache.json --tc "$TC" \
    --out "$NEW" --meta-out /work/pi/mix_meta_r3t2m_sm.json ) > "$P/r3_mix_r3t2m_sm.log" 2>&1 || { say "★ make_mix 失敗 → 学習に触らず止める"; tail -20 "$P/r3_mix_r3t2m_sm.log"; exit 1; }
cp "$NEW/MIX.md" "$P/r3_mix_r3t2m_sm.md" 2>/dev/null
"$HOME/venv_parc/bin/python" - "$MIX/MIX.md" "$NEW/MIX.md" <<'PY' || { say "★ 配合の表が元と合わない → 学習に触らず止める"; exit 1; }
import sys
def rows(f):   # カテゴリ × ソースの表: | カテゴリ | <ソース> | 一意 | 重み付き | 基タスク種類 | … → (一意, 基タスク種類)
    r = {}
    for l in open(f):
        c = [x.strip().strip("*") for x in l.split("|")]
        if len(c) > 6 and c[1] in ("合計", "Robot Initial States", "Camera Viewpoints", "Sensor Noise", "Objects Layout"):
            r[c[1]] = (c[3], c[5])
    return r
a, b = rows(sys.argv[1]), rows(sys.argv[2])
print("  元   ", a); print("  新   ", b)
sys.exit(0 if len(a) == 5 and a == b else 1)
PY
k=$(ls "$NEW/stride8" | grep -c '\.npz$'); ks=$(ls "$NEW/stride8" | grep -c "^${SEL}__ppds1[123]_i0__")
say "新しい配合 $k 本(うち平滑化 ppds11〜13 が $ks 本)"

# (3) 保存の合図 → 学習器が再開点を書いて抜ける → レーンが push して抜ける
say "学習器に保存の合図(/work/.save_now)"
touch /work/.save_now
for _ in $(seq 1 90); do kill -0 "$TRP" 2>/dev/null || break; sleep 10; done
if kill -0 "$TRP" 2>/dev/null; then rm -f /work/.save_now; say "★ 15 分たっても学習器が抜けない → 合図を消して止める(配合は差し替えない)"; exit 1; fi
grep -a "止まる前の保存\|PARC_EXIT_AFTER_SAVE" "$P/r3_train_r3t2m.log" | tail -2
[ -s "$P/resume_r3/r3t2m/state.pt" ] || { say "★ 再開点($P/resume_r3/r3t2m)が無い → 止める(配合は差し替えない)"; exit 1; }
ls -la "$P/resume_r3/r3t2m"
for _ in $(seq 1 150); do kill -0 "$LP" 2>/dev/null || break; sleep 10; done
kill -0 "$LP" 2>/dev/null && { say "★ 学習レーンが 25 分たっても抜けない(push 待ち?)→ 止める。再開点はある"; exit 1; }
tail -3 "$P/r3_train.log"

# (4) 配合の差し替え
mv "$MIX" "$OLD" && mv "$NEW" "$MIX" || { say "★ 配合の差し替えに失敗"; exit 1; }
say "配合を差し替えた($MIX ← 平滑化、元は $OLD)"

# (5) 同じ環境で学習レーンを起こし直す(R3_GEN_POOLS だけ dgte_t2sm。配合はあるので作り直さない・ベンチも済み → 再開点から続き)
sz=$(stat -c %s "$P/r3_train_r3t2m.log")
"$HOME/venv_parc/bin/python" - "$CWD" "$SEL" <<'PY'
import os, sys, subprocess
raw = open("/work/trlane_env_r3t2m.bin", "rb").read().decode(errors="replace").split("\0")
env = dict(kv.split("=", 1) for kv in raw if "=" in kv)
env["R3_GEN_POOLS"] = sys.argv[2]
log = open(os.path.expanduser("~/data/parc/r3_train.log"), "a")
p = subprocess.Popen(["bash", "/work/kit/oft_gpu/r3_pi.sh"], cwd=sys.argv[1], env=env, stdin=subprocess.DEVNULL, stdout=log,
                     stderr=subprocess.STDOUT, start_new_session=True)
print("  学習レーン pid", p.pid, "TAG", env.get("TAG"), "R3_GEN_POOLS", env["R3_GEN_POOLS"], "R3_END_BY", env.get("R3_END_BY"), flush=True)
PY
for _ in $(seq 1 60); do   # 起こし直した後の出力(sz バイト目より後)に [sft] の行が出るまで(最大 20 分)
  sleep 20
  tail -c +$((sz + 1)) "$P/r3_train_r3t2m.log" | tr '\r' '\n' | grep -aq '^\[sft\] ' && break
done
tail -c +$((sz + 1)) "$P/r3_train_r3t2m.log" | tr '\r' '\n' | grep -a "resume-dir\|続きから\|Traceback\|Error" | tail -3
tail -c +$((sz + 1)) "$P/r3_train_r3t2m.log" | tr '\r' '\n' | grep -a '^\[sft\] ' | tail -2
nvidia-smi --query-gpu=memory.used --format=csv,noheader
say "R3T2M_SWITCH_DONE"
