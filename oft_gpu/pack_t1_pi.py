#!/usr/bin/env python3
"""★ 10/31 T1 を r3t1m(暗記した π)に替えるときの提出物を作る(作るだけ。提出はユーザーの了承の後)。records/2026-10-30/r3x.md。
finals_pi(サーバ・vendor・hf_cache・requirements・ライセンス)+ ckpt の重みと前後処理 → <out>/ と <out>.zip(symlink は実体にする)。
サーバの書き換え(採点は env を渡さない = 既定がそのまま出し方になる、parc2026-grader-passes-no-env):
  --mode E … そのまま / G … GOLDEN の既定を "0"(固定ノイズ)/ R … RTC の既定を ON
  [AUTOFIX] のエピソードごとの print(正面の鮮鋭度 = 観測由来の起動後の出力)を消す。判定そのものは残す(parc2026-submission-output-rules)
確かめ: compile(ast.parse は __future__ の位置違反を見逃す)・設定ファイルのビルドパス・validate_submission.py --static・sha256。
env なしで起動しての確かめは r3_envfree_check.py --srv-root <out>(展開したものをそのまま使う)。
  usage: ~/venv_pi/bin/python pack_t1_pi.py --ckpt /work/pi/runs/pi_r3t1m/ckpt_96000 --mode G --out /work/sub_t1_r3t1m96k_G [--slim] [--zip]
"""
import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True); ap.add_argument("--mode", required=True, choices=["E", "G", "R"])
ap.add_argument("--out", required=True); ap.add_argument("--zip", action="store_true")
ap.add_argument("--kit", default="/work/kit")
ap.add_argument("--slim", action="store_true", help="モデルで BF16 の引数だけ F32 → BF16(読み込み後は同じ値、約 1.3GB 小さい)")
a = ap.parse_args()
KIT = Path(a.kit); FP = KIT / "finals_pi"; OUT = Path(a.out); CK = Path(a.ckpt).resolve()

src = (FP / "policy_server.py").read_text()
PATCH = {"G": ('GOLDEN = os.environ.get("PARC_GOLDEN", "")', 'GOLDEN = os.environ.get("PARC_GOLDEN", "0")'),
         "R": ('RTC_ON = os.environ.get("PARC_RTC", "") == "1"', 'RTC_ON = os.environ.get("PARC_RTC", "1") == "1"')}
if a.mode in PATCH:
    old, new = PATCH[a.mode]
    assert src.count(old) == 1, f"{a.mode}: 既定の行が 1 か所でない"
    src = src.replace(old, new)
pat = re.compile(r'\n[ \t]*print\(f"\[AUTOFIX\][^\n]*\n(?:[ \t]*f"[^\n]*\n){1,3}')
assert len(pat.findall(src)) == 1, "[AUTOFIX] の print が 1 か所でない"
src = pat.sub("\n", src)
assert "[AUTOFIX]" not in src
compile(src, "policy_server.py", "exec")

if OUT.exists():
    shutil.rmtree(OUT)
(OUT / "model_weights" / "policy").mkdir(parents=True)
(OUT / "policy_server.py").write_text(src)
for f in ("requirements.txt", "THIRD_PARTY_LICENSES.md"):
    shutil.copy2(FP / f, OUT / f)
ign = shutil.ignore_patterns("__pycache__", "*.pyc", ".DS_Store")
shutil.copytree(FP / "vendor", OUT / "vendor", symlinks=False, ignore=ign)
shutil.copytree(FP / "model_weights" / "hf_cache", OUT / "model_weights" / "hf_cache", symlinks=False, ignore=ign)
for f in sorted(CK.iterdir()):
    if f.is_file() and (f.suffix in (".json", ".safetensors")):
        shutil.copy2(f, OUT / "model_weights" / "policy" / f.name)

# ビルドパス(ユーザー名・box の置き場)が設定ファイルに残っていないか
bad = []
for f in OUT.rglob("*.json"):
    t = f.read_text(errors="replace")
    for s in ("/home/", "/work/", "/Users/", "katsuki", "USER"):
        if s in t:
            bad.append(f"{f.relative_to(OUT)}: {s}")
if bad:
    sys.exit("★ ビルドパスが残っている → " + "; ".join(bad[:5]))
if a.slim:
    # ★ 最終 ckpt は学習した部分を F32 で保存する(途中の ckpt は BF16)。サーバのモデルで BF16 の引数(127 個)だけ BF16 に落とす。
    #   load_state_dict は引数の dtype へ copy_ するので読み込み後は同じ値(下で copy_ を真似て 1 本ずつ確かめる)。
    #   モデルで F32 の引数(82 個)は落とさない(落とすと評価した 96k より粗くなる)
    import os
    for k_, v_ in (("HF_HUB_CACHE", OUT / "model_weights/hf_cache"), ("HF_HOME", OUT / "model_weights/hf_cache"),
                   ("HF_HUB_OFFLINE", "1"), ("TRANSFORMERS_OFFLINE", "1")):
        os.environ[k_] = str(v_)   # サーバと同じ(同梱の hf_cache・オフライン)
    import torch
    import torch.nn.init as I
    from safetensors import safe_open
    from safetensors.torch import load_file, save_file
    sys.path.insert(0, str(FP / "vendor"))
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.factory import get_policy_class
    mp = OUT / "model_weights/policy/model.safetensors"
    cfg = PreTrainedConfig.from_pretrained(str(OUT / "model_weights/policy"))
    names = ["uniform_", "normal_", "trunc_normal_", "xavier_uniform_", "xavier_normal_", "kaiming_uniform_", "kaiming_normal_", "orthogonal_"]
    saved = {n: getattr(I, n) for n in names if hasattr(I, n)}; tn, tu = torch.Tensor.normal_, torch.Tensor.uniform_
    noop = lambda t, *x, **k: t  # noqa: E731
    try:
        for n in saved:
            setattr(I, n, noop)
        torch.Tensor.normal_ = noop; torch.Tensor.uniform_ = noop
        ptype = json.loads((OUT / "model_weights/policy/config.json").read_text())["type"]
        mdt = {k: v.dtype for k, v in get_policy_class(ptype)(cfg).state_dict().items()}
    finally:
        for n, f in saved.items():
            setattr(I, n, f)
        torch.Tensor.normal_ = tn; torch.Tensor.uniform_ = tu
    with safe_open(str(mp), "pt") as f:
        meta = f.metadata()
    sd = load_file(str(mp)); n_cast = 0
    for k, t in list(sd.items()):
        if t.dtype == torch.float32 and mdt.get(k) == torch.bfloat16:
            c = t.to(torch.bfloat16); p = torch.empty_like(c); p.copy_(t)
            assert torch.equal(p, c), k
            sd[k] = c; n_cast += 1
    save_file(sd, str(mp), metadata=meta)
    print(f"slim: F32 → BF16 {n_cast} 個(モデルで BF16 の引数だけ)→ {mp.stat().st_size / 1e9:.2f}GB")
links = [str(p.relative_to(OUT)) for p in OUT.rglob("*") if p.is_symlink()]
assert not links, f"symlink が残った: {links[:3]}"
w = json.load(open(OUT / "model_weights/policy/config.json"))
print(f"{OUT}: mode {a.mode}・重み {CK.name}({(OUT / 'model_weights/policy/model.safetensors').stat().st_size / 1e9:.2f}GB)・"
      f"config type {w.get('type')} dtype {w.get('dtype')} n_action_steps {w.get('n_action_steps')}")
print("サーバの既定:", [l.strip() for l in src.splitlines() if re.match(r"\s*(GOLDEN|RTC_ON|IMG_FIX|AUTOFIX) = os.environ", l)])

if a.zip:
    z = OUT.with_suffix(".zip")
    with zipfile.ZipFile(z, "w", allowZip64=True) as zf:
        for p in sorted(OUT.rglob("*")):
            if p.is_file():
                zf.write(p, p.relative_to(OUT).as_posix(),
                         compress_type=zipfile.ZIP_STORED if p.suffix == ".safetensors" else zipfile.ZIP_DEFLATED)
    h = hashlib.sha256()
    with open(z, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    print(f"{z}: {z.stat().st_size / 1e9:.2f}GB sha256 {h.hexdigest()}")
    vs = next((v for v in (KIT / "validate_submission.py", Path.home() / "r3x/validate_submission.py") if v.exists()), KIT / "validate_submission.py")   # ★ 10/31 box は ~/r3x にしか無い回があった(rc 2)
    r = subprocess.run([sys.executable, str(vs), str(z), "--static"], capture_output=True, text=True)
    print("validate_submission --static rc", r.returncode); print((r.stdout + r.stderr)[-1500:])
