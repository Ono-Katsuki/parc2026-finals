#!/bin/bash
# ★ 11/02 T3 の椀・皿の縁つまみ(teacher_x --rim)の続き。記録 records/2026-10-30/r3x.md「縁つまみ」。
#   r3_gen_grid_box.sh(TAG=rim1)は失敗する課題でも 16 向き × 3 init を回し、box では 1 回 2〜6 分かかって箱の終わり(22:46 UTC)に間に合わない
#   → 親を止め(掃引 a の先生 4 本はそのまま)、ここで (1) 手本の少ない椀 23 課題(t3_rim_depth.txt)の init を作って 4 本ずつ回し、
#   (2) 掃引 a の先生が終わったら、掃引 a で成功した課題だけ残りの init(3 本)を回す。出力は r3t3m_data.sh が拾う pool_t3g1101_* の名前。
#   usage: setsid nohup bash ~/r3x/rim_b.sh >> ~/data/parc/rim_b.log 2>&1 < /dev/null &
set -uo pipefail
K=/work/kit; P=$HOME/data/parc; PY=$HOME/venv_parc/bin/python
say() { echo "$(date '+%m/%d %H:%M') rim_b: $*"; }
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl MUJOCO_EGL_DEVICE_ID=0 PYTHONPATH=/work/LIBERO-plus:$K PARC_LIBERO=/work/LIBERO-plus MPLBACKEND=Agg \
       PYTHONUNBUFFERED=1 TV1_FF=1 TV1_TNOISE=0.05 TX_XSCENE=1 TX_BLACK_REDRAW=6
cd "$K"
W=/work/t3g1101_rim2; L=$W/logs; mkdir -p "$L"
INIT1=/work/t3_grid_init_rim1_s1; INIT2=/work/t3_grid_init_rim2
DEPTH=$K/work/evalcfg/t3_rim_depth.txt
[ -s "$DEPTH" ] && [ -d "$INIT1" ] || { say "★ $DEPTH か $INIT1 が無い → 止める"; exit 1; }
tx() {  # tx <課題(|区切り)> <init の置き場> <本数> <種> <出力> <ログ> <shard>
  nice -n 10 "$PY" work/teacher/teacher_x.py --tasks work/t3_grid --exclude-bench /nonexistent --mech "A|D|E" --only "$1" \
    --inits "$3" --vis --vis-force --init-dir "$2" --seed "$4" --shard "$7" --out "$5" --rim > "$6" 2>&1
}
# 1) 深さ: init(種 22・4 本)→ 先生 2 本
say "深さ: init を作る($(grep -c . "$DEPTH") 課題)"
nice -n 10 "$PY" work/make_init_grid.py --tasks-file "$DEPTH" --out "$INIT2" --n 4 --tries 60 --seed 22 --only-missing --scan --borrow > "$L/init.log" 2>&1
D2=$(ls "$INIT2" 2>/dev/null | sed 's/\.pruned_init$//' | grep -xFf "$DEPTH" | paste -sd'|' -)
say "深さ: init $(echo "$D2" | tr '|' '\n' | grep -c .) 課題 → 先生 2 本(pool_t3g1101_rim2a)"
if [ -n "$D2" ]; then
  for i in 0 1; do tx "$D2" "$INIT2" 4 $((6320 + i)) "$P/pool_t3g1101_rim2a" "$L/tx_depth_$i.log" "$i/2" & done
fi
# 2) 掃引 a の先生(rim1a を書いている teacher_x)の終わりを待つ
say "待機: 掃引 a の先生"
while :; do
  n=0; for p in /proc/[0-9]*; do case "$(tr '\0' ' ' < "$p/cmdline" 2>/dev/null)" in *teacher_x.py*pool_t3g1101_rim1a*) n=$((n + 1));; esac; done
  [ "$n" -eq 0 ] && break; sleep 60
done
OK1=$(ls "$P/pool_t3g1101_rim1a" 2>/dev/null | grep 'npz$' | sed 's/__i[0-9]*\.npz$//' | sort -u | grep -xFf <(ls "$INIT1" | sed 's/\.pruned_init$//') | paste -sd'|' -)
say "掃引 a の成功 $(echo "$OK1" | tr '|' '\n' | grep -c .) 課題 → 残りの init 3 本を先生 3 本(pool_t3g1101_rim1b)"
if [ -n "$OK1" ]; then
  for i in 0 1 2; do tx "$OK1" "$INIT1" 3 $((6360 + i)) "$P/pool_t3g1101_rim1b" "/work/t3g1101_rim1/logs/tx_b_$i.log" "$i/3" & done
fi
wait
cp -r /work/t3_grid_init_rim1 "$P/t3_grid_init_rim1" 2>/dev/null; cp -r "$INIT2" "$P/t3_grid_init_rim2" 2>/dev/null   # 手本の再現用(小さい)
"$PY" - "$P/pool_t3g1101_rim1a" "$P/pool_t3g1101_rim1b" "$P/pool_t3g1101_rim2a" <<'PYR'
import json, glob, sys
from collections import Counter
for d in sys.argv[1:]:
    rs = [r for f in glob.glob(d + "/summary_*.json") for r in json.load(open(f))]
    ok = [r for r in rs if r["ok"]]
    why = Counter(r["why"].split(" 内訳")[0][-14:] for r in rs if not r["ok"])
    print(f"  {d.split('/')[-1]}: 試行 {len(rs)}・成功 {len(ok)}・成功した課題 {len({r['task'] for r in ok})} / {len({r['task'] for r in rs})}  失敗 {dict(why.most_common(5))}")
PYR
command -v parc-home-sync >/dev/null && ( flock -w 900 9; parc-home-sync data-push > /dev/null 2>&1 ) 9>/work/.push.lock
say "RIM_B_DONE"
