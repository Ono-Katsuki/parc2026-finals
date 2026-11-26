"""採取済みタスクを初期配置 50 個で採り直す(2026-09-10 深夜、多様性と速度)。
- CHOSEN の設定(default/regrasp/.../mid_*)で rh_official を --inits 50 で回す。
- 成功軌跡の中央が 245 step 以上のタスクは --mag-scale 1.5 を足す(方策は実演より遅く動く)。
- 採用は「新しい本数 ≥ 旧本数」のときだけ(多様性を減らさない)。旧 npz は pool_t3_broad_bak に退避。
"""
import argparse, glob, json, re, subprocess, sys, shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parents[1]
PY = str(R / "venv/bin/python")
_MID = ["--above", "0.26", "--clear", "0.24", "--lift", "0.14", "--mag-scale", "1.5"]
_TALL = ["--above", "0.30", "--clear", "0.28", "--lift", "0.18", "--mag-scale", "1.5"]
CFG = {
    "default": [], "regrasp": ["--grasp-jitter", "0.012"], "regrasp2": ["--grasp-jitter", "0.022"],
    "book": ["--above", "0.16", "--clear", "0.15", "--lift", "0.07", "--mag-scale", "1.50", "--rot-scale", "0.15"],
    "mid_fresh": _MID, "mid_slow": ["--above", "0.26", "--clear", "0.24", "--lift", "0.14"],
    "mid_jit": _MID + ["--grasp-jitter", "0.012"], "tall_fresh": _TALL,
}

def synth_cfg(name: str):
    """HS_CONFIGS=synth の梯子(harvest_search.SYNTH_LADDERS)から設定名で (args, script) を引く。"""
    import importlib.util, os
    os.environ["HS_CONFIGS"] = "synth"
    sp = importlib.util.spec_from_file_location("hs", str(R / "work/harvest_search.py"))
    m = importlib.util.module_from_spec(sp); sys.argv = ["x"]; sp.loader.exec_module(m)
    for lad in m.SYNTH_LADDERS.values():
        for c in lad:
            if c[0] == name:
                return list(c[1]), (c[3] if len(c) > 3 else "work/rh_official.py")
    return None


def chosen(paths=None):
    m = {}
    for f in (paths or ["work/pool_t3_broad/CHOSEN.json"] + sorted(glob.glob("work/logs/nshard*/CHOSEN.json"))):
        p = R / f
        if p.exists():
            for k, v in json.loads(p.read_text()).items():
                if v.get("harvested"): m[k] = v
    return m

def stats(npz):
    if not npz.exists(): return 0, 0
    z = np.load(npz, allow_pickle=True)
    ls = [len(z[k]) for k in z.files if k.startswith("action_")]
    return len(ls), (int(np.median(ls)) if ls else 0)

def run_one(task, cfg, extra, out, init_dir, log, script="work/rh_official.py", inits=50, cfg_args=None, grasp_json="work/pool_t3_broad/grasp_poses.json"):
    args = [PY, str(R / script), "--bddl-dir", "work/t3_pool/train", "--init-dir", init_dir,
            "--pool-human", "work/pool_human", "--grasp-json", grasp_json,
            "--tasks", task, "--inits", str(inits), "--out", out] + (cfg_args if cfg_args is not None else CFG.get(cfg, [])) + extra
    try:
        p = subprocess.run(args, capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=3600, cwd=R)
        Path(log).write_text(p.stdout + "\n--- stderr ---\n" + p.stderr)
        m = re.findall(r"→ 成功 (\d+)/(\d+)", p.stdout)
        return (int(m[-1][0]), int(m[-1][1])) if m else (0, 0)
    except subprocess.TimeoutExpired:
        Path(log).write_text("timeout"); return (0, 0)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init-dir", default="work/t3_pool_init50")
    ap.add_argument("--out", default="work/pool_t3_broad50")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--slow", type=int, default=245)
    ap.add_argument("--adopt", action="store_true")
    ap.add_argument("--force-mag", type=float, default=0.0, help="全タスクに --mag-scale を強制(速度の採り直し)")
    ap.add_argument("--adopt-ratio", type=float, default=1.0, help="採用条件: 新本数 ≥ 旧本数×この値")
    ap.add_argument("--chosen", default="", help="CHOSEN.json(synth プール用)")
    ap.add_argument("--pool", default="work/pool_t3_broad", help="旧本数を測るプール(差し替え先)")
    ap.add_argument("--inits", type=int, default=50)
    ap.add_argument("--ladder", default="", help="synth なら設定名を harvest_search.SYNTH_LADDERS から引く")
    ap.add_argument("--alt-mag", action="store_true", help="別設定の採取: mag-scale 2.0↔1.5 を入れ替える(多様性)")
    ap.add_argument("--grasp-json", default="")
    a = ap.parse_args()
    ch = chosen([a.chosen]) if a.chosen else chosen()
    (R / a.out).mkdir(exist_ok=True); (R / "work/logs/rh50").mkdir(exist_ok=True)
    gj = a.grasp_json or (str(Path(a.pool) / "grasp_poses.json") if (R / a.pool / "grasp_poses.json").exists() else "work/pool_t3_broad/grasp_poses.json")
    jobs = []
    for t, v in sorted(ch.items()):
        old = R / a.pool / f"{t}__off.npz"
        n0, med0 = stats(old)
        cfg = v.get("config") or "default"
        extra = []
        script = "work/rh_official.py"; cfg_args = None
        if a.ladder == "synth":
            got = synth_cfg(cfg)
            if got is None:
                print(f"  設定不明 {cfg} → 飛ばす {t[:50]}", flush=True); continue
            cfg_args, script = got
            if a.alt_mag:
                cfg_args = [("1.5" if x == "2.0" else "2.0" if x == "1.5" else x) if cfg_args[j-1:j] == ["--mag-scale"] else x for j, x in enumerate(cfg_args)]
                if "--mag-scale" not in cfg_args: cfg_args = cfg_args + ["--mag-scale", "1.5"]
        if a.force_mag:
            extra = ["--mag-scale", str(a.force_mag)]
            base_cfg = [x for x in CFG.get(cfg, [])]
            if "--mag-scale" in base_cfg:
                i = base_cfg.index("--mag-scale"); del base_cfg[i:i+2]
            CFG[cfg + "@"] = base_cfg; cfg = cfg + "@"
        elif med0 >= a.slow and "--mag-scale" not in CFG.get(cfg, []): extra = ["--mag-scale", "1.5"]
        if not (R / a.init_dir / f"{t}.pruned_init").exists():
            print(f"  init なし → 旧 init で {t[:50]}", flush=True); init_dir = "work/t3_pool_init"
        else: init_dir = a.init_dir
        jobs.append((t, cfg, extra, n0, med0, init_dir, script, cfg_args))
    print(f"{len(jobs)} タスク / 並列 {a.jobs} / inits {a.inits} / alt-mag {a.alt_mag}", flush=True)
    res = {}
    with ThreadPoolExecutor(a.jobs) as ex:
        futs = {ex.submit(run_one, t, cfg, extra, a.out, init_dir, R / "work/logs/rh50" / f"{t[:80]}.log", script, a.inits, cfg_args, gj): (t, cfg, extra, n0, med0) for t, cfg, extra, n0, med0, init_dir, script, cfg_args in jobs}
        for f in futs:
            t, cfg, extra, n0, med0 = futs[f]
            ok, n = f.result()
            n1, med1 = stats(R / a.out / f"{t}__off.npz")
            res[t] = dict(cfg=cfg, extra=extra, old=(n0, med0), new=(n1, med1))
            print(f"  {t[:54]:56} {cfg:9} {'fast' if extra else '    '} 旧 {n0:2d}本/{med0:3d}step → 新 {n1:2d}本/{med1:3d}step", flush=True)
    (R / "work/logs/reharvest50.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    if a.adopt:
        bak = R / (a.pool + "_bak"); bak.mkdir(exist_ok=True); took = 0
        for t, r in res.items():
            if r["new"][0] >= max(int(r["old"][0] * a.adopt_ratio + 0.999), 1):
                src = R / a.out / f"{t}__off.npz"; dst = R / a.pool / f"{t}__off.npz"
                if dst.exists(): shutil.copy2(dst, bak / dst.name)
                shutil.copy2(src, dst); took += 1
        print(f"  ★ 差し替え {took}/{len(res)} タスク(新本数 ≥ 旧本数のみ)。旧版は {bak}", flush=True)
    return 0

if __name__ == "__main__":
    sys.exit(main())
