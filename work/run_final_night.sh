#!/bin/zsh
# 初期状態の作り直し完了 → 全タスクの採取(3 並列) → π 学習(2026-09-09 深夜)。
#   ★ 順序ミスの修正: 前回は初期状態の生成中に採取が完走してしまい、26 タスクで止まった。
#     新しい初期状態(順方向終了状態)で採り直せば、失敗した 40 タスクも通る可能性が高い
#     (失敗の主因は掴みで、掴みは初期配置に強く依存する)。
#   ★ 失敗タスクの把持姿勢キャッシュは捨てる。古い初期配置で探した姿勢が悪い可能性があるため。
cd ~/dev/PARC2026_pre
export PYTHONPATH=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw
setopt nullglob
# ★ pdb 対策(2026-09-09 深夜): LIBERO の base_region_sampler は配置に失敗すると pdb に落ちる。
#   stdin が生きていると入力待ちで永久停止する(3 シャードが 4 分で CPU 3 秒だけ使って停止)。
#   すべての python 実行で `< /dev/null` を付ける。
STOP=work/logs/STOP; N=${N:-6}
say() { echo "$(date '+%m/%d %H:%M') $*" }
free_gb() { df -g / | tail -1 | awk '{print $4}' }
# ★ free だけ見ると inactive(再利用可)を数えず、実際は余っているのに止まる(2026-09-09 実測: free 4GB / inactive 8GB)。
mem_gb()  { vm_stat | awk '/page size/{ps=$8} /Pages free/{f=$3} /Pages inactive/{i=$3} END{printf "%d", (f+i)*ps/1073741824}' }
ntask()   { ls work/pool_t3_broad/*.npz 2>/dev/null | wc -l | tr -d ' ' }
gate() {
  [ -e "$STOP" ] && { say "★ STOP フラグあり。$3 を実行しない"; return 1; }
  local f=$(free_gb) m=$(mem_gb)
  [ "$f" -ge "$1" ] || { say "★ 空き ${f}GB < $1GB。$3 を実行しない"; return 1; }
  [ "$m" -ge "$2" ] || { say "★ メモリ free ${m}GB < $2GB。$3 を実行しない"; return 1; }
  say "  ゲート通過: 空き ${f}GB / メモリ free ${m}GB"
}

say "初期状態の作り直しの完了を待つ"
while ! grep -q INIT_FWD_DONE work/logs/after_fetch.log 2>/dev/null; do sleep 60; done
say "初期状態 完了: $(ls work/t3_pool_init/*.pruned_init 2>/dev/null | wc -l | tr -d ' ') 個"

say "=== 失敗タスクの把持姿勢キャッシュを捨てる ==="
venv/bin/python - <<'PY'
import json, glob
from pathlib import Path
cp = Path("work/pool_t3_broad/CHOSEN.json")
fail = [k for k, v in json.loads(cp.read_text()).items() if not v.get("harvested")] if cp.exists() else []
n = 0
for f in ["work/pool_t3_broad/grasp_poses.json"] + glob.glob("work/logs/*shard*/grasp_poses.json"):
    p = Path(f)
    if not p.exists(): continue
    d = json.loads(p.read_text())
    d2 = {k: v for k, v in d.items() if not any(k.startswith(t + "::") for t in fail)}
    n += len(d) - len(d2)
    p.write_text(json.dumps(d2, indent=1))
print(f"  失敗 {len(fail)} タスク / 把持姿勢を {n} 件破棄(新しい初期配置で探し直す)")
PY

say "=== 採取($N 並列、A 優先、失敗分も再試行) ==="
gate 10 6 "採取" || exit 1
say "  開始時点 $(ntask) タスク"
pids=()
for i in $(seq 1 $N); do
  sd=work/logs/fshard$i; mkdir -p $sd
  cp work/pool_t3_broad/CHOSEN.json $sd/CHOSEN.json 2>/dev/null
  cp work/pool_t3_broad/grasp_poses.json $sd/grasp_poses.json 2>/dev/null
  venv/bin/python work/harvest_search.py --inits 15 --shard $i/$N --state-dir $sd \
    < /dev/null > work/logs/fharvest_s$i.log 2>&1 &
  pids+=($!); say "  シャード $i 起動"; sleep 8
done
for p in $pids; do wait $p; done
venv/bin/python - <<'PY'
import json, glob, collections
from pathlib import Path
m = {}
p = Path("work/pool_t3_broad/CHOSEN.json")
if p.exists(): m.update(json.loads(p.read_text()))
for f in sorted(glob.glob("work/logs/fshard*/CHOSEN.json")):
    for k, v in json.loads(Path(f).read_text()).items():
        if v.get("harvested") or k not in m: m[k] = v
p.write_text(json.dumps(m, indent=2, ensure_ascii=False))
meta = json.loads(Path("work/t3_pool/BENCH.json").read_text())
ok = [k for k, v in m.items() if v.get("harvested")]
print(f"  ★ 採取成功 {len(ok)} / 機構別 {dict(collections.Counter(meta.get(s,{}).get('mechanism','?')[0] for s in ok))}")
PY
say "採取終了 / 採取できたタスク $(ntask)"

n=$(ntask)
[ "$n" -ge 25 ] || { say "★ 採取 $n は少なすぎる。π 学習へ進まない"; exit 1; }
say "=== π 学習 ==="
gate 22 12 "π 学習" || exit 1
zsh work/run_pi_broad.sh > work/logs/pi_broad_chain.log 2>&1
say "PI_DONE rc=$?"
grep -E "★ 成功|bench|逆転 .* 順方向|checkpoint sha" work/logs/pi_broad_chain.log | tail -6
say "FINAL_NIGHT_DONE"
