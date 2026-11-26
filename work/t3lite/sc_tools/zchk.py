# zip の中の重みと学習の最終 ckpt を、型をそろえて 1 本ずつ値で比べる
import sys, zipfile, tempfile, shutil, torch
from safetensors import safe_open
z = zipfile.ZipFile(sys.argv[1]); d = tempfile.mkdtemp(dir="/work"); n = "model_weights/policy/model.safetensors"
with z.open(n) as s, open(d + "/m.safetensors", "wb") as o: shutil.copyfileobj(s, o, 1 << 24)
bad = 0; cast = 0
with safe_open(d + "/m.safetensors", "pt") as fa, safe_open(sys.argv[2] + "/model.safetensors", "pt") as fb:
    ka, kb = sorted(fa.keys()), sorted(fb.keys()); assert ka == kb, "キーが違う"
    for k in ka:
        a, b = fa.get_tensor(k), fb.get_tensor(k)
        if a.dtype != b.dtype: cast += 1; b = b.to(a.dtype)
        if a.shape != b.shape or not torch.equal(a, b): bad += 1
shutil.rmtree(d); print("ZCHK 本数", len(ka), "型違い", cast, "値の不一致", bad)
