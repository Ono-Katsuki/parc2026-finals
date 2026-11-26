#!/bin/bash
# ★ 11/01 T3 格子の手本 0 本のマスの取り直しを box の CPU でも回す(ユーザーの指示)。記録 records/2026-10-30/r3x.md。
#   Mac の work/r3_gen_grid.sh(PASS=4、種 4)と同じ手順を bash・EGL で: make_init_grid.py で init(種 5・--tries 60・--scan・--borrow)
#   → init 1 本目で全課題(掃引 a)→ 残りの init(掃引 b)。先生 = teacher_x(--vis --vis-force、TX_XSCENE=1・TX_BLACK_REDRAW=6)。
#   一覧は Mac で作る work/evalcfg/t3_grid_p5.txt(手本 0 本の 296 マスから、Mac の PASS=4 で埋まったものを除いた残り全部。PASS=4 で外した
#   引き出しの小物・ST4 の棚・接触が主・関節も入れる = 試す回数を増やす)。出力 ~/data/parc/pool_t3g1101_p5{a,b}(S3 へ push される)。
#   学習(T3・r3t2m)の横で回すので nice 10。teacher_x と make_init_grid は本選リポを ~/dev/PARC2026_final で読む → /work/finrepo への symlink。
#   usage: NSH=6 setsid nohup bash ~/r3x/r3_gen_grid_box.sh >> ~/data/parc/r3_gen_grid_box.log 2>&1 < /dev/null &
set -uo pipefail
K=/work/kit; P=$HOME/data/parc; PY=$HOME/venv_parc/bin/python
# ★ 11/01 深さ(ユーザーの指示): 手本のあるマスに新しい init で手本を足す回にも使う。
#   TAG=d6 PASS=6 SEED=6 NI=12 LIST=work/evalcfg/t3_grid_depth.txt(課題名だけ)→ 出力 ~/data/parc/pool_t3g1101_d6{a,b}
LIST=${LIST:-$K/work/evalcfg/t3_grid_p5.txt}; NSH=${NSH:-6}; SEED=${SEED:-5}; NI=${NI:-3}; PASS=${PASS:-5}; TAG=${TAG:-p5}
# ★ 11/01 DIRECT=1: 直線で動く先生(teacher_x --direct)で解く(手本 0 本のマスの広さ用)。TRIES で init の試行の上限
TXA=(); [ "${DIRECT:-0}" = 1 ] && TXA=(--direct)
# ★ 11/02 RIM=1: 椀・皿の縁つまみの先生(teacher_x --rim)。引き出しの中の椀など、人手の掴みを写すと当たる・掴めないマス用(Mac の試し 4/12 init・3/6 課題)
[ "${RIM:-0}" = 1 ] && TXA=(--rim)
# ★ 11/01 NFILE=<TSV: 課題・init の本数・試行の上限>: 課題ごとに init の本数を変える(Mac の PASS=7 と同じ)。NI は上限(掃引 b は min(NI-1, 本数-1))
NARGS=(); [ -n "${NFILE:-}" ] && NARGS=(--n-file "$NFILE")
INIT=/work/t3_grid_init_$TAG; OUT=$P/pool_t3g1101_$TAG; W=/work/t3g1101_$TAG; L=$W/logs; mkdir -p "$W" "$L" "$INIT"
say() { echo "$(date '+%m/%d %H:%M') grid_box: $*"; }
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl MUJOCO_EGL_DEVICE_ID=0 PYTHONPATH=/work/LIBERO-plus:$K PARC_LIBERO=/work/LIBERO-plus MPLBACKEND=Agg \
       PYTHONUNBUFFERED=1 TV1_FF=1 TV1_TNOISE=0.05 TX_XSCENE=1 TX_BLACK_REDRAW=6
[ -e "$HOME/dev/PARC2026_final" ] || { mkdir -p "$HOME/dev"; ln -sfn /work/finrepo "$HOME/dev/PARC2026_final"; }
[ -f "$HOME/dev/PARC2026_final/compe/t3/register.py" ] || { say "★ 本選リポ(compe/t3)が無い → 止める"; exit 1; }
[ -s "$LIST" ] && [ -f "$K/work/t3_grid/BENCH.json" ] || { say "★ $LIST か $K/work/t3_grid が無い → 止める"; exit 1; }
cd "$K"
NT=$(grep -c . "$LIST"); say "PASS=$PASS 開始(課題 $NT・シャード $NSH・init $NI 本/課題・種 $SEED)"
# 1) 初期状態(シャードごとに並列)
for i in $(seq 0 $((NSH - 1))); do
  awk -v i=$i -v n=$NSH '(NR - 1) % n == i' "$LIST" > "$W/init_$i.txt"
  nice -n 10 "$PY" work/make_init_grid.py --tasks-file "$W/init_$i.txt" --out "$INIT" --n $NI --tries ${TRIES:-60} --seed $SEED --only-missing --scan --borrow "${NARGS[@]}" \
    > "$L/init_$i.log" 2>&1 &
done
wait
NAMES=$W/teach.txt
"$PY" - "$LIST" "$INIT" > "$NAMES" <<'PYN'
import sys
from pathlib import Path
for n in (l.strip() for l in open(sys.argv[1]) if l.strip()):
    if (Path(sys.argv[2]) / f"{n}.pruned_init").exists():
        print(n)
PYN
NI_OK=$(grep -c . "$NAMES"); say "初期状態 $NI_OK / $NT 課題(ログ $L/init_*.log)"
[ "$NI_OK" -gt 0 ] || { say "★ init が 1 つも無い"; exit 1; }
# 1.5) init を 1 本目(掃引 a)と残り(掃引 b)に切り分ける(Mac 版と同じ)
"$PY" - "$NAMES" "$INIT" <<'PYS'
import sys, torch, numpy as np
from pathlib import Path
src = Path(sys.argv[2]); a = Path(f"{src}_s0"); b = Path(f"{src}_s1"); a.mkdir(exist_ok=True); b.mkdir(exist_ok=True)
na = nb = 0
for n in (l.strip() for l in open(sys.argv[1]) if l.strip()):
    x = np.asarray(torch.load(src / f"{n}.pruned_init", weights_only=False))
    torch.save(x[:1], a / f"{n}.pruned_init"); na += 1
    if len(x) > 1:
        torch.save(x[1:], b / f"{n}.pruned_init"); nb += 1
print(f"  掃引 a {na} 課題 / 掃引 b {nb} 課題")
PYS
# 2) 先生(--shard i/NSH は init のある課題を名前順に割る)
for SW in a b; do
  if [ $SW = a ]; then SINIT=${INIT}_s0; SNI=1; SOFF=0; else SINIT=${INIT}_s1; SNI=$((NI - 1)); SOFF=50; fi
  SONLY=$(grep -xFf <(ls "$SINIT" | sed 's/\.pruned_init$//') "$NAMES" | paste -sd'|' -)
  [ -n "$SONLY" ] || { say "掃引 $SW は課題が無い"; continue; }
  say "掃引 $SW 開始(init $SNI 本/課題・$(echo "$SONLY" | tr '|' '\n' | grep -c .) 課題 → ${OUT}$SW)"
  # ★ 11/01 NFILE の掃引 b: 本数の多い課題から、いま一番軽いシャードへ詰める(名前順の --shard i/NSH だと偏る、Mac の PASS=7 と同じ)
  SHF=$W/shards_$SW.txt; rm -f "$SHF"
  if [ "$SW" = b ] && [ -n "${NFILE:-}" ]; then
    "$PY" - "$SINIT" "$NSH" "$SONLY" > "$SHF" <<'PYB'
import sys, torch, numpy as np
from pathlib import Path
d = Path(sys.argv[1]); k = int(sys.argv[2]); want = set(sys.argv[3].split("|"))
w = sorted(((len(np.asarray(torch.load(p, weights_only=False))), p.name[: -len(".pruned_init")]) for p in d.glob("*.pruned_init")
            if p.name[: -len(".pruned_init")] in want), reverse=True)
bins = [[0, []] for _ in range(k)]
for n, t in w:
    b = min(bins, key=lambda x: x[0]); b[0] += n; b[1].append(t)
for s, ts in bins:
    print(s, "|".join(ts))
PYB
    say "  シャードの init 本数 $(cut -d' ' -f1 "$SHF" | paste -sd' ' -)"
  fi
  for i in $(seq 0 $((NSH - 1))); do
    if [ -s "$SHF" ]; then SO=$(sed -n "$((i + 1))p" "$SHF" | cut -d' ' -f2); SH=0/1; else SO=$SONLY; SH=$i/$NSH; fi
    [ -n "$SO" ] || continue
    nice -n 10 "$PY" work/teacher/teacher_x.py --tasks work/t3_grid --exclude-bench /nonexistent --mech "A|D|E" --only "$SO" \
      --inits $SNI --vis --vis-force --init-dir "$SINIT" --seed $((6100 + 10 * PASS + SOFF + i)) --shard $SH --out "${OUT}$SW" "${TXA[@]}" \
      > "$L/tx_${SW}_$i.log" 2>&1 &
  done
  wait
  say "掃引 $SW 終わり 手本 $(ls "${OUT}$SW"/*.npz 2>/dev/null | wc -l) 本"
done
cp -r "$INIT" "$P/t3_grid_init_$TAG" 2>/dev/null   # init も ~/data へ(手本の再現用、小さい)
"$PY" - "${OUT}a" "${OUT}b" <<'PYR'
import json, glob, sys
from collections import Counter
rs = [r for d in sys.argv[1:] for f in glob.glob(d + "/summary_*.json") for r in json.load(open(f))]
ok = [r for r in rs if r["ok"]]
why = Counter(r["why"][:14] for r in rs if not r["ok"])
print(f"  試行 {len(rs)}・成功 {len(ok)}・成功した課題 {len({r['task'] for r in ok})} / {len({r['task'] for r in rs})}")
print("  失敗の内訳", dict(why.most_common(8)))
PYR
command -v parc-home-sync >/dev/null && ( flock -w 900 9; parc-home-sync data-push > /dev/null 2>&1 ) 9>/work/.push.lock
say "GRID_BOX_DONE"
