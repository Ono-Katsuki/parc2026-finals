# π フルパラの再開点(params.pt = 学習対象 fp32)から評価用 checkpoint を作る(10/02、box で step 993 を書き出した)。CPU だけで動く。
#   python work/pi_export_resume.py <ベースの policy dir> <再開点 dir> <出力 dir>
# 学習器の save_ckpt と同じ形: save_pretrained(config.json + model.safetensors)+ ベースの前処理設定を写す。各パラメータはベースと同じ dtype に戻す。
# ★ CPU で読むと config の device が cpu に書き換わる(cpu は「使えない device」にならず、採点・Mac でも CPU で動く)→ ベースの config.json に戻す
import os, sys, json, shutil, time
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TORCHDYNAMO_DISABLE="1", TORCH_COMPILE_DISABLE="1")
from pathlib import Path
KIT = Path(__file__).resolve().parent.parent
for p in (KIT / "work", KIT, KIT / "work/repack/vendor"):
    sys.path.insert(0, str(p))
import torch
from lerobot.policies.pi05.modeling_pi05 import PI05Policy

base, rd, dst = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
t = time.time()
st = torch.load(rd / "state.pt", map_location="cpu", weights_only=False)
print(f"再開点 step {st['step']} / 予定 {st['steps']}・面 {st.get('surface')}・batch {st.get('batch')}", flush=True)
pol = PI05Policy.from_pretrained(str(base))
prm = torch.load(rd / "params.pt", map_location="cpu")
own = dict(pol.named_parameters())
miss_model = [n for n in prm if n not in own]
print(f"学習対象 {len(prm)} 個 / モデル {len(own)} 個・モデルに無い {len(miss_model)}・再開点に無い {len([n for n in own if n not in prm])}", flush=True)
if miss_model:
    raise SystemExit("★ 名前が合わない: " + ", ".join(miss_model[:5]))
diff = 0.0
with torch.no_grad():
    for n, q in own.items():
        if n in prm:
            new = prm[n].to(q.dtype)
            diff = max(diff, float((new.float() - q.data.float()).abs().max()))
            q.data = new
print(f"ベースからの最大の差 {diff:.3e}(0 なら学習が載っていない)", flush=True)
if diff == 0.0:
    raise SystemExit("★ 差が 0")
dst.mkdir(parents=True, exist_ok=True)
pol.save_pretrained(str(dst))
bc = json.loads((base / "config.json").read_text()); sc = json.loads((dst / "config.json").read_text())
dk = sorted(k for k in set(bc) | set(sc) if bc.get(k) != sc.get(k))
print("config の差:", {k: (bc.get(k), sc.get(k)) for k in dk}, flush=True)
if set(dk) - {"device"}:
    raise SystemExit("★ device 以外にも差がある")
shutil.copy2(base / "config.json", dst / "config.json")
for f in sorted(base.iterdir()):
    if f.is_file() and not (dst / f.name).exists():
        shutil.copy2(f, dst / f.name)
(dst / "PI_FULL_SOURCE.json").write_text(json.dumps({"step": st["step"], "planned_steps": st["steps"], "surface": st.get("surface"),
    "batch": st.get("batch"), "data": st.get("data"), "from": str(rd)}, ensure_ascii=False, indent=1))
print(f"書き出し {dst}({time.time() - t:.0f} 秒)", sorted(x.name for x in dst.iterdir()), flush=True)
