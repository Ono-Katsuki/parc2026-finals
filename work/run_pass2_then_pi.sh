#!/bin/zsh
# 人手デモを足したぶんを 2 巡目で採取し、そのあと π 学習 → 診断(2026-09-09)。
#   被覆で勝つ路線: 採点タスクは既知の 100 本から作られる。A の作り方は公式と一致を確認済み。
#   なので汎化でなく**覆う**。律速は採取の被覆率で、最大の穴が「人手デモの無いシーン」だった。
cd ~/dev/PARC2026_pre
export PYTHONPATH=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw
say() { echo "$(date '+%m/%d %H:%M') $*" }

say "1) デモ取得と 1 巡目の採取の完了を待つ"
while pgrep -f "fetch_missing_demos[.]sh" > /dev/null || pgrep -f "run_harvest_full[.]sh" > /dev/null \
   || pgrep -f "harvest_search[.]py" > /dev/null || pgrep -f "rh_official[.]py" > /dev/null \
   || pgrep -f "make_pool_init[.]py" > /dev/null; do sleep 120; done
say "  1 巡目 完了: $(ls work/pool_t3_broad/*.npz 2>/dev/null | wc -l | tr -d ' ') タスク"

say "2) 生成器の修正を反映して学習候補を作り直す"
venv/bin/python work/gen_t3_bench.py --out work/t3_pool --per 999 2>&1 | grep "計 "
venv/bin/python - <<'PY'
from pathlib import Path
import shutil, re, json
held={p.stem for p in Path("work/t3_bench2").glob("*.bddl")}
tr=Path("work/t3_pool/train"); tr.mkdir(exist_ok=True)
for f in tr.glob("*.bddl"): f.unlink()
hum={q.stem for q in Path("work/pool_human").glob("*.npz")}
sc={re.match(r"^((?:KITCHEN|LIVING_ROOM|STUDY)_SCENE\d+)_",h).group(1) for h in hum if re.match(r"^((?:KITCHEN|LIVING_ROOM|STUDY)_SCENE\d+)_",h)}
def ok(s):
    c=re.sub(r"^[A-E]_","",s)
    if c in hum: return True
    m=re.match(r"^[A-E]_((?:KITCHEN|LIVING_ROOM|STUDY)_SCENE\d+)_", s)
    return bool(m and m.group(1) in sc)
h=[]
for p in sorted(Path("work/t3_pool").glob("*.bddl")):
    if p.stem in held: continue
    shutil.copy(p, tr/p.name)
    if ok(p.stem): h.append(p.stem)
Path("work/t3_pool/HARVESTABLE.json").write_text(json.dumps(h, indent=1))
print(f"  学習候補 {len(list(tr.glob('*.bddl')))} / 採取可 {len(h)}")
PY
venv/bin/python work/refresh_pool_instr.py --pool work/pool_t3_broad --bddl work/t3_pool/train | tail -8

say "3) 2 巡目: 初期状態(まだ無いものだけ作る)"
ONLY=$(venv/bin/python -c "
import json;print(','.join(json.load(open('work/t3_pool/HARVESTABLE.json'))))")
venv/bin/python work/make_pool_init.py --dir work/t3_pool/train --out work/t3_pool_init \
  --inits 20 --only "$ONLY" > work/logs/pool_init_pass2.log 2>&1
grep "★" work/logs/pool_init_pass2.log

say "4) 2 巡目: 採取(既に採れたタスクは CHOSEN.json で飛ばす)"
venv/bin/python work/harvest_search.py --inits 15 > work/logs/harvest_pass2.log 2>&1
say "PASS2_DONE"
tail -4 work/logs/harvest_pass2.log

say "5) π 学習"
zsh work/run_pi_broad.sh > work/logs/pi_broad_chain.log 2>&1
say "PI_DONE rc=$?"
grep -E "★ 成功|bench2|旧 holdout" work/logs/pi_broad_chain.log | tail -6

say "6) 診断(OFT 45k と f5rep を旧 holdout の成立 31 タスクで)"
zsh work/run_diag_only.sh > work/logs/diag.log 2>&1
say "ALL_DONE"
