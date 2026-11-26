import argparse, json, math, os, subprocess, sys, time, hashlib
from pathlib import Path
ap = argparse.ArgumentParser()
for k in ["--model", "--vendor", "--data", "--loader", "--meta", "--out", "--lr"]: ap.add_argument(k)
ap.add_argument("--steps", type=int, default=0); ap.add_argument("--save-every", type=int, default=500)
ap.add_argument("--batch", type=int, default=4); ap.add_argument("--accum", type=int, default=16); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--epochs", type=float, default=0); ap.add_argument("--resume"); ap.add_argument("--resume-check", action="store_true")
ap.add_argument("--save-opt", action="store_true"); ap.add_argument("--bench", type=int, default=0)
a = ap.parse_args()
def sig(d):
    g = Path(d) / "GROUPS.json"
    if not g.is_file(): return None
    h = hashlib.sha1(g.read_bytes())
    for sub in sorted(json.loads(g.read_text())):
        s = Path(d) / sub / "SELECT.json"; h.update(sub.encode()); h.update(s.read_bytes() if s.is_file() else b"-")
    return h.hexdigest()[:16]
if a.resume_check:
    st = json.loads((Path(a.resume) / "trainer_state.json").read_text()); assert (Path(a.resume) / "optimizer.pt").is_file()
    print(f"★ --resume-check OK: step {st['step']}、n_main {st['n_main']}", flush=True); sys.exit(0)
n_main = 0
for g in json.loads((Path(a.data) / "GROUPS.json").read_text()):
    for f, eps in json.loads((Path(a.data) / g / "SELECT.json").read_text()).items(): n_main += sum(eps.values()) * int(os.environ.get("FAKE_NMUL") or 10)
dsig = sig(a.data)
n_steps = a.steps
if a.epochs > 0:
    n_steps = int(math.ceil(a.epochs * n_main / a.batch)); n_steps = int(math.ceil(n_steps / a.save_every) * a.save_every)
    print(f"★ --epochs {a.epochs}: 学習サンプル {n_main:,} / batch {a.batch} → {n_steps:,} step", flush=True)
out = Path(a.out); out.mkdir(parents=True, exist_ok=True); (out / "STEPS.txt").write_text(f"{n_steps}\n")
start = 0
if a.resume:
    src = Path(a.resume)
    if not (src / "trainer_state.json").exists() and (src.with_name(src.name + ".new") / "trainer_state.json").exists(): src = src.with_name(src.name + ".new")
    st = json.loads((src / "trainer_state.json").read_text())
    for k, want in (("n_main", n_main), ("batch", a.batch), ("accum", a.accum), ("seed", a.seed), ("lr", float(a.lr))):
        if st.get(k) != want: raise SystemExit(f"★ --resume: {k} が違う(保存時 {st.get(k)} / 今回 {want})")
    if st.get("data_sig") and dsig and st["data_sig"] != dsig: raise SystemExit("★ --resume: 配合の中身が違う")
    start = int(st["step"])
    if start >= n_steps: raise SystemExit(f"★ --resume: 保存 step {start} ≥ 目標 {n_steps}")
    print(f"★ --resume: step {start + 1} から {n_steps} まで", flush=True)
rd = os.environ.get("PARC_RESUME_DIR"); re_ = int(os.environ.get("PARC_RESUME_EVERY") or 0); rhook = os.environ.get("PARC_RESUME_HOOK"); chook = os.environ.get("PARC_CKPT_HOOK")
die = int(os.environ.get("FAKE_DIE_AT") or 0); hooks = []
hang = int(os.environ.get("FAKE_HANG_AT") or 0); tsl = float(os.environ.get("FAKE_TRAIN_SLEEP") or 0)
def save(d, opt=False, step=0):
    d.mkdir(parents=True, exist_ok=True)
    (d / "adapter_model.safetensors").write_bytes(b"A" * 5000); (d / "adapter_config.json").write_text('{"lora_alpha": 16}')
    (d / "action_head--150000_checkpoint.pt").write_bytes(b"H" * 3000); (d / "proprio_projector--150000_checkpoint.pt").write_bytes(b"P" * 300)
    if opt:
        (d / "optimizer.pt").write_bytes(b"O" * 9000)
        (d / "trainer_state.json").write_text(json.dumps({"step": step, "n_main": n_main, "batch": a.batch, "accum": a.accum, "seed": a.seed, "lr": float(a.lr), "data_sig": dsig}))
for step in range(start + 1, n_steps + 1):
    if step % 20 == 0: print(f"step {step}/{n_steps}  loss 0.1", flush=True)
    if step % a.save_every == 0 and step < n_steps:
        save(out / f"ckpt_{step}"); print(f"保存 {out}/ckpt_{step}", flush=True)
        if chook: hooks.append(subprocess.Popen([chook, str(out / f"ckpt_{step}"), str(step), str(n_steps)]))
    if rd and re_ and step % re_ == 0 and step < n_steps:
        new = Path(rd + ".new"); import shutil; shutil.rmtree(new, ignore_errors=True); save(new, True, step); shutil.rmtree(rd, ignore_errors=True); os.rename(new, rd)
        print(f"保存(続きから学習する状態) {rd} step {step}", flush=True)
        if rhook: subprocess.Popen([rhook, rd, str(step)])
    if die and step == die: print(f"★ FAKE_DIE_AT {die} で落ちる", flush=True); sys.exit(1)
    if hang and step == hang:
        print(f"★ FAKE_HANG_AT {hang} で止まる(インスタンス停止の模擬)", flush=True)
        while True: time.sleep(1)
    if tsl and step % 1000 == 0: time.sleep(tsl)
save(out / f"ckpt_{n_steps}", a.save_opt, n_steps); print(f"保存 {out}/ckpt_{n_steps}", flush=True)
for h in hooks: h.wait()
print("★ 学習完了。", flush=True)
