#!/bin/zsh
# ★ 11/03 T3 の提出候補 π r3t3m2 90k(HF pi/r3/r3t3m2/sub_t3_r3t3m2_90000_G.zip、sha256 ac73cb17)を Mac の u40 で測る(t3lite と同じ機械で比べる。ユーザーの指示)。
#   zip を HTTP の範囲指定で丸ごと取り出し(zip 本体は置かない)、zip に入っているサーバを env なし(採点と同じ)で起動 → u40(40 課題 × 2)。
#   usage: nohup zsh work/t3lite/mac_pi90k_u40.sh > work/t3lite/mac_pi90k_u40.log 2>&1 &
set -uo pipefail
cd ~/dev/PARC2026_pre
L=work/t3lite; D=$L/pi90k; PY=./venv/bin/python; PORT=8476; R=$L/u40_pi90k.json
say() { echo "$(date -u '+%m/%d %H:%M:%S') mac_pi90k_u40: $*"; }
export PYTHONPATH=$HOME/dev/LIBERO-plus PARC_LIBERO=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw MAGICK_HOME=/opt/homebrew PYTHONUNBUFFERED=1
if [ ! -f $D/.complete ]; then
  say "zip を範囲指定で取り出す"
  $PY - $D <<'PY' || { say "★ 取り出しに失敗"; exit 1; }
import io, os, shutil, sys, time, zipfile
sys.path.insert(0, "work/t2eval")
from pathlib import Path
from huggingface_hub import hf_hub_url
from zip_member_extract import HttpRangeFile, REPO
dst = Path(sys.argv[1]); tmp = dst.with_name(dst.name + ".tmp"); shutil.rmtree(tmp, ignore_errors=True); tmp.mkdir(parents=True)
tok = Path("~/.hf_token_models").expanduser().read_text().strip()
z = zipfile.ZipFile(io.BufferedReader(HttpRangeFile(hf_hub_url(REPO, "pi/r3/r3t3m2/sub_t3_r3t3m2_90000_G.zip", repo_type="dataset"), tok), buffer_size=32 << 20))
t0 = time.time()
for i in z.infolist():
    if i.filename.endswith("/"):
        continue
    p = tmp / i.filename; p.parent.mkdir(parents=True, exist_ok=True)
    with z.open(i) as s, open(p, "wb") as d:   # CRC は zipfile が確かめる
        shutil.copyfileobj(s, d, 64 << 20)
    if i.file_size > 50e6:
        print(f"  {i.filename} {i.file_size / 1e9:.2f}GB({time.time() - t0:.0f} 秒)", flush=True)
shutil.rmtree(dst, ignore_errors=True); os.rename(tmp, dst); (dst / ".complete").write_text("pi/r3/r3t3m2/sub_t3_r3t3m2_90000_G.zip\n")
print("取り出し済み", len(z.infolist()), "ファイル")
PY
fi
if [ ! -f $L/u40_pi90k.done ]; then
  ( cd $D && exec env -i HOME=$HOME PATH=/usr/bin:/bin $HOME/dev/PARC2026_pre/venv/bin/python policy_server.py --port $PORT ) > $L/srv_pi90k.log 2>&1 &
  SP=$!
  for i in $(seq 1 120); do curl -s -o /dev/null http://127.0.0.1:$PORT/health && break; grep -q Traceback $L/srv_pi90k.log && break; sleep 5; done
  curl -s -o /dev/null http://127.0.0.1:$PORT/health || { say "★ サーバが起動しない"; tail -5 $L/srv_pi90k.log; kill $SP 2>/dev/null; exit 1; }
  say "u40 を測る(サーバの起動時の行: $(grep -a -E 'GOLDEN|AUTOFIX' $L/srv_pi90k.log | head -2 | tr '\n' ' '))"
  $PY work/eval_t3_policy.py --meta work/t3_train/BENCH.json --server-url http://127.0.0.1:$PORT --max-steps 300 --limit 0 \
      --bddl-dir work/t3_u55 --episodes 2 --init-dir work/t3_u55_init --out $R > $L/eval_u40_pi90k.log 2>&1
  kill $SP 2>/dev/null; wait $SP 2>/dev/null
  touch $L/u40_pi90k.done
fi
./venv/bin/python - "$R" work/evalcfg/t3_u40_nodemo.txt <<'PYS'
import json, sys
r = json.load(open(sys.argv[1])); nd = {l.strip() for l in open(sys.argv[2]) if l.strip() and not l.startswith("#")}
def summ(xs, name):
    if not xs: return
    ok = sum(1 for x in xs if x.get("done") and not x.get("collided"))
    lift = sum(1 for x in xs if (x.get("obj_lift_max") or 0) >= 0.03)
    ee = sorted(x.get("ee_to_obj_min", 9) for x in xs)
    print(f"  {name}: 成功 {ok}/{len(xs)}・3cm 持ち上げ {lift}・最接近 中央 {ee[len(ee) // 2] * 100:.1f}cm・衝突 {sum(1 for x in xs if x.get('collided'))}")
key = lambda x: next((n for n in nd if n in x.get("task", "")), None)
summ(r, "u40 全体"); summ([x for x in r if key(x)], "手本 0 本の課題"); summ([x for x in r if not key(x)], "手本ありの課題")
PYS
say "PI90K_U40_DONE"
