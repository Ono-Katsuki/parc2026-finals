#!/bin/bash
# ★ 10/31 T1 を上げきる段取り(ユーザーの指示)。記録 records/2026-10-30/r3x.md の事前の判定どおりに box で続ける。
#   (1) r3t1ms の 28k の評価(r3t1ms.log の R3T1MS_DONE)を待つ
#   (2) 候補 = 14k と 28k のうち memG の成功が多い方(同じなら両方成功の対で手先 jerk の中央が小さい方)
#   (3) t1_pack.sh で候補の zip を作り、env なしで確かめて HF へ(提出はユーザーの了承の後)
#   (4) T3 の学習(oft/train_oft_sft.py)が動き出して 10 分たち、GPU の空きが 26GB 以上になったら r3t1ms2(2 周目の手本 dgte_t1sm2 で 14k)
#   ブラウザのログインが切れても box だけで進む。
#   usage: setsid nohup bash ~/r3x/t1_next.sh >> ~/r3x/t1_next.log 2>&1 < /dev/null &
set -uo pipefail
P=$HOME/data/parc
say() { echo "$(date '+%m/%d %H:%M') t1_next: $*"; }
gpu_free() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -dc 0-9; }
t3_running() { local p; for p in /proc/[0-9]*; do case "$(tr '\0' ' ' < "$p/cmdline" 2>/dev/null)" in *oft/train_oft_sft.py*) return 0;; esac; done; return 1; }

# (1)
for _ in $(seq 1 240); do grep -q R3T1MS_DONE "$P/r3t1ms.log" 2>/dev/null && break; sleep 60; done
grep -q R3T1MS_DONE "$P/r3t1ms.log" || { say "★ r3t1ms が 4h で終わらない → 止める"; exit 1; }
say "r3t1ms の評価が終わった"

# (2)
if [ -f "$P/results/r3_r3t1msc28000_memG/DONE" ]; then
  pick=$("$HOME/venv_parc/bin/python" - "$P" <<'PY'
import sys, glob, json
from pathlib import Path
import numpy as np
P = Path(sys.argv[1])
def load(d):
    r = {}
    for f in glob.glob(str(d / "*.npz")):
        try:
            z = np.load(f, allow_pickle=True); m = json.loads(str(z["meta"])); e = m["episodes"][0]
        except Exception:
            continue
        st = np.asarray(z["state_0"], np.float64)
        j = float(np.linalg.norm(np.diff(st[:, :3], 3, axis=0) / 0.05 ** 3, axis=1).mean()) if len(st) >= 4 else float("nan")
        r[m["task_id"]] = (bool(e.get("success")) and not e.get("collided"), j)
    return r
A = load(P / "results/r3_r3t1msc14000_memG"); B = load(P / "results/r3_r3t1msc28000_memG")
ks = [t for t in A if t in B]; both = [t for t in ks if A[t][0] and B[t][0]]
sa = sum(A[t][0] for t in ks); sb = sum(B[t][0] for t in ks)
ja = float(np.median([A[t][1] for t in both])); jb = float(np.median([B[t][1] for t in both]))
print(f"  14k {sa} / 28k {sb}(対 {len(ks)}・両方成功 {len(both)} の手先 jerk {ja:.3f} / {jb:.3f})", file=sys.stderr)
print("28k" if (sb > sa or (sb == sa and jb < ja)) else "14k")
PY
)
else
  pick=14k; say "(28k の memG が無い → 14k)"
fi
if [ "$pick" = 28k ]; then NAME=r3t1msc28000; CK=/work/pi/runs/pi_r3t1ms/checkpoint; else NAME=r3t1msc14000; CK=/work/pi/runs/pi_r3t1ms/ckpt_14000; fi
say "T1 の候補 = $NAME($CK)"

# (3)
bash ~/r3x/t1_pack.sh "$CK" "$NAME" r3t1ms >> ~/r3x/t1_pack.log 2>&1
grep "T1_PACK_DONE $NAME" ~/r3x/t1_pack.log | tail -1 || say "★ t1_pack が最後まで行っていない(~/r3x/t1_pack.log)→ r3t1ms2 は続ける"

# (4)
for _ in $(seq 1 90); do t3_running && break; sleep 60; done
t3_running && { say "T3 の学習が動いている → 10 分待って GPU の空きを測る"; sleep 600; } || say "(T3 の学習が 90 分たっても見えない → GPU の空きだけで決める)"
for _ in $(seq 1 360); do [ "$(gpu_free)" -ge 26000 ] && break; sleep 60; done
f=$(gpu_free); [ "${f:-0}" -ge 26000 ] || { say "★ GPU の空きが 6h たっても 26GB に届かない($f MiB)→ r3t1ms2 は起こさない"; exit 1; }
say "GPU の空き $f MiB → r3t1ms2 を起こす(出発点 $CK・手本 dgte_t1sm2・14k step)"
nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader
env TAG=r3t1ms2 R3T1MS_BASE="$CK" R3T1MS_STEPS=14000 R3T1MS_CKPT=14000 R3T1MS_LR=1.25e-5 R3T1MS_PORT0=8570 R3T1MS_PAR=3 R3T1MS_SETS=memG \
    R3T1MS_SRC=dgte_t1sm2 R3T1MS_PREFER=ppds14_i0,ppds15_i0,ppds16_i0 R3T1MS_NEED="$HOME/r3x/smsel_t1b.log:SMOOTH_SEL_DONE dgte_t1sm" \
    R3T1M_CAND="$NAME" setsid nohup bash ~/r3x/launch_r3t1ms_v2.sh >> "$P/r3t1ms2.log" 2>&1 < /dev/null &
sleep 300; grep -v '^\[sft\]' "$P/r3t1ms2.log" | tail -8; tail -c 400 "$P/r3_train_r3t1ms2.log" 2>/dev/null | tr '\r' '\n' | tail -2
nvidia-smi --query-gpu=memory.used --format=csv,noheader
say "T1_NEXT_DONE"
