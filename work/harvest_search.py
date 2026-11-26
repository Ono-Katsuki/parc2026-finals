#!/usr/bin/env python3
"""タスクごとに採取の設定を**探索**してから本採取する(2026-09-09)。

rh_official.py の above/clear/lift/mag_scale/cap/b1/b2 は、公式 4 タスクに
手で入れた値(TASK_OPT)である。生成した逆転タスクは既定値に落ちるので、
幾何が違うと「目標の 3.6cm 上で止まる」「掴めない」で 0/20 になる(実測)。
74 タスクを手で調整はできないので、**把持姿勢と同じように sim で選ばせる**。

候補は公式 4 タスクで実際に効いた設定そのもの。籠・皿・棚・2目標という
異なる幾何に対して人手で見つかった点なので、探索の初期値として妥当。

    default   : 既定
    soup      : 籠から出す(浅い余裕)
    redmug    : 皿から出す(高いクリアランス)
    book      : 棚から下ろす(速い運搬 + 回転を殺す)
    twomugs   : 長い経路(巡航上限を上げ、降下予算を切り詰める)

各候補を --inits 3 --dry で試し、2/3 以上通ったらその設定で本採取。
把持姿勢は --grasp-json で共有するので、2 回目以降の候補は探索をやり直さない。

使い方:
  PYTHONPATH=~/dev/LIBERO-plus MUJOCO_GL=glfw venv/bin/python work/harvest_search.py \
      --bddl-dir work/t3_pool/train --init-dir work/t3_pool_init --out work/pool_t3_broad
"""
from __future__ import annotations
import argparse, json, os, re, subprocess, sys, time
from pathlib import Path

R = Path(__file__).resolve().parent.parent
PY = str(R / "venv/bin/python")

# ★ 当初は公式 4 本の手調整値 5 通りを試したが、**全部同じ結果**だった(実測 2026-09-09)。
#   失敗の 3/4 は fail=grasp で、しかも把持姿勢は grasp_poses.json に**キャッシュ**されるため
#   5 候補が同じ悪い姿勢を再利用していた。探索軸が外れていた。
#   → 掴めないときは把持姿勢のキャッシュを捨てて揺らし直す方向に変える。
CONFIGS = [
    ("default",  []),
    ("regrasp",  ["--grasp-jitter", "0.012"], "drop_grasp"),
    ("regrasp2", ["--grasp-jitter", "0.022"], "drop_grasp"),
    ("book",     ["--above", "0.16", "--clear", "0.15", "--lift", "0.07",
                  "--mag-scale", "1.50", "--rot-scale", "0.15"]),
]
# ★ 2026-09-10 深夜: 籠/トレイ族の梯子。失敗の実体は (1) 接近・運搬の経路が低く籠を 1.2m 吹き飛ばす、
#   (2) 把持探索が容器の縁をつまむ候補(指幅 0.006)を採用し容器ごと持ち上げる、の 2 つ。
#   (1) は高い経路(above 0.26/clear 0.24)、(2) は rh_official の探索修正+キャッシュ破棄で直す。
#   高い経路は遅いので mag-scale 1.5 で補う(ketchup: 0.30/0.28 は 281step、0.26/0.24+1.5 は 222step)。
_MID = ["--above", "0.26", "--clear", "0.24", "--lift", "0.14", "--mag-scale", "1.5"]
_TALL = ["--above", "0.30", "--clear", "0.28", "--lift", "0.18", "--mag-scale", "1.5"]
if os.environ.get("HS_CONFIGS") == "night2":
    CONFIGS = [
        ("mid_fresh",  _MID, "drop_grasp"),
        # トレイ(butter)は並進 1.5 倍の接近でトレイを 11〜157mm 押す。倍率なしで降りる
        ("mid_slow",   ["--above", "0.26", "--clear", "0.24", "--lift", "0.14"]),
        ("mid_jit",    _MID + ["--grasp-jitter", "0.012"]),
        ("tall_fresh", _TALL, "drop_grasp"),
    ]


# ★ 2026-09-10 昼: エージェント 4 体の成果を族別の梯子に。4 番目の要素で呼ぶスクリプトを切り替える
#   (本体へのマージは事故の元なので、族別の改良版をそのまま使う)。デモ長は中央 150 step 以下が要件。
_GR = "work/rh_official_grasp.py"; _BK = "work/rh_official_basket.py"
_FAST = ["--mag-scale", "2.0"]
_TRAY_F2 = ["--xy-tol", "0.010", "--align-cap", "0.6", "--yaw", "off", "--above", "0.16", "--clear", "0.13",
            "--mag-scale", "2.0", "--cap", "1.3"]
_TRAY_YAW = ["--xy-tol", "0.010", "--align-cap", "0.6", "--yaw", "auto", "--yaw-rate", "0.14", "--above", "0.16",
             "--clear", "0.13", "--mag-scale", "2.0", "--cap", "1.3"]
_BASKET_YAW = ["--xy-tol", "0.010", "--align-cap", "0.6", "--yaw", "auto", "--above", "0.26", "--clear", "0.24",
               "--lift", "0.14", "--mag-scale", "2.0", "--cap", "1.3"]
_BOOK2 = ["--above", "0.16", "--clear", "0.15", "--lift", "0.07", "--mag-scale", "2.0", "--rot-scale", "0.15",
          "--search-inits", "3"]
_REDMUG2 = ["--above", "0.18", "--clear", "0.22", "--mag-scale", "2.0", "--search-inits", "3"]
_PAN = "work/rh_official_pan.py"; _DR = "work/rh_official_drawer.py"
_PAN_HANG = ["--drag-mode", "hang", "--cand-set", "root", "--clear", "0.30", "--above", "0.16", "--lay", "0.12",
             "--lay-steps", "20,30,18,1", "--mag-scale", "2.0"]
_DRAWER_BOWL = ["--lift", "0.11", "--above", "0.12", "--search-inits", "2", "--mag-scale", "2.0"]
SYNTH_LADDERS = {
    "pan":     [("pan_hang", _PAN_HANG, "drop_grasp", _PAN), ("pan_hang15", [x if x != "2.0" else "1.5" for x in _PAN_HANG], "drop_grasp", _PAN)],
    "drawer":  [("drawer_bowl", _DRAWER_BOWL, "drop_grasp", _DR), ("drawer_bowl15", [x if x != "2.0" else "1.5" for x in _DRAWER_BOWL], "drop_grasp", _DR)],
    # ★ 要件は「中央 200 step 以下」(成功時の実行はデモの 1.06 倍)。2.0 倍で把持が落ちるなら 1.5 倍へ戻す段を末尾に置く
    "generic": [("fast", _FAST), ("fast_regrasp", _FAST + ["--grasp-jitter", "0.012"], "drop_grasp"),
                ("mug2", _REDMUG2, "drop_grasp", _GR), ("book2", _BOOK2, "drop_grasp", _GR),
                ("std15", ["--mag-scale", "1.5"], "drop_grasp"), ("std15_regrasp", ["--mag-scale", "1.5", "--grasp-jitter", "0.012"], "drop_grasp")],
    "tray":    [("tray_f2", _TRAY_F2, "drop_grasp", _BK), ("tray_yaw", _TRAY_YAW, "drop_grasp", _BK),
                ("fast", _FAST, "drop_grasp")],
    "basket":  [("basket_yaw", _BASKET_YAW, "drop_grasp", _BK), ("tray_f2", _TRAY_F2, "drop_grasp", _BK),
                ("fast", _FAST, "drop_grasp")],
    "mug":     [("mug2", _REDMUG2, "drop_grasp", _GR), ("mug2_s5", _REDMUG2[:-2] + ["--search-inits", "5"], "drop_grasp", _GR),
                ("mug2_cap", _REDMUG2 + ["--cap", "1.3", "--above", "0.16"], "drop_grasp", _GR),
                ("fast", _FAST, "drop_grasp"),
                ("fast_regrasp", _FAST + ["--grasp-jitter", "0.012"], "drop_grasp"),
                ("mug15", ["--above", "0.18", "--clear", "0.22", "--mag-scale", "1.5", "--search-inits", "3"], "drop_grasp", _GR)],
    "book":    [("book2", _BOOK2, "drop_grasp", _GR), ("book_fast", ["--above", "0.16", "--clear", "0.15", "--lift", "0.07",
                "--mag-scale", "2.0", "--rot-scale", "0.15"], "drop_grasp"), ("fast", _FAST, "drop_grasp"),
                ("book15", ["--above", "0.16", "--clear", "0.15", "--lift", "0.07", "--mag-scale", "1.5", "--rot-scale", "0.15",
                            "--search-inits", "3"], "drop_grasp", _GR)],
}


def ladder_for(task: str):
    t = task.lower()
    if "frying_pan" in t and "stove" in t: return SYNTH_LADDERS["pan"]
    if "bowl_in_the_top_drawer" in t or "bowl_in_the_bottom_drawer" in t or "drawer_of_the_cabinet_and_put_the_bowl_in_it" in t:
        return SYNTH_LADDERS["drawer"]   # 引き出しの**中**の丼だけ(天面に置く丼は generic)
    if "tray" in t: return SYNTH_LADDERS["tray"]
    if "basket" in t: return SYNTH_LADDERS["basket"]
    if "mug" in t: return SYNTH_LADDERS["mug"]
    if "book" in t: return SYNTH_LADDERS["book"]
    return SYNTH_LADDERS["generic"]


def impossible() -> set[str]:
    p = R / "work/evalcfg/t3_impossible.txt"
    if not p.exists(): return set()
    return {ln.strip() for ln in p.read_text().splitlines() if ln.strip() and not ln.startswith("#")}


def drop_grasp(gj: str, task: str) -> None:
    """そのタスクの把持姿勢だけキャッシュから消す(鍵は `<task>::<obj>`)。"""
    p = Path(gj)
    if not p.exists():
        return
    import json as _j
    d = _j.loads(p.read_text())
    d = {k: v for k, v in d.items() if not k.startswith(task + "::")}
    p.write_text(_j.dumps(d, indent=1))


_OK = re.compile(r"→ 成功 (\d+)/(\d+)")


def run(args: list[str], log: Path, script: str = "work/rh_official.py") -> tuple[int, int, str]:
    """rh_official(または族別の改良版)を 1 回まわして (成功数, 試行数, 末尾) を返す。"""
    # ★ LIBERO の base_region_sampler は物体を配置できないとき **pdb に落ちる**。
    #   stdin が生きていると入力待ちで永久に止まる(2026-09-09 深夜、3 シャードが 4 分で
    #   CPU 3 秒だけ使って停止していた)。stdin を塞いで即 BdbQuit にする。
    #   さらに保険で時間上限を置く(1 タスクの採取は最長でも 20 分程度)。
    try:
        p = subprocess.run([PY, str(R / script)] + args,
                           capture_output=True, text=True,
                           stdin=subprocess.DEVNULL, timeout=1800)
    except subprocess.TimeoutExpired as e:
        log.write_text((e.stdout or "") + "\n★ 30 分で打ち切り\n")
        return 0, 0, "timeout"
    log.write_text(p.stdout + "\n--- stderr ---\n" + p.stderr)
    m = _OK.findall(p.stdout)
    if not m:
        return 0, 0, (p.stderr or p.stdout)[-300:]
    ok, n = m[-1]
    return int(ok), int(n), ""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bddl-dir", default=str(R / "work/t3_pool/train"))
    ap.add_argument("--init-dir", default=str(R / "work/t3_pool_init"))
    ap.add_argument("--out", default=str(R / "work/pool_t3_broad"))
    ap.add_argument("--pool-human", default=str(R / "work/pool_human"))
    ap.add_argument("--probe-inits", type=int, default=3)
    ap.add_argument("--probe-pass", type=int, default=2, help="採用に必要な成功数")
    ap.add_argument("--inits", type=int, default=20, help="本採取の init 本数")
    ap.add_argument("--only", default="")
    # ★ 並列化のため、共有すると壊れる状態ファイル(把持姿勢・採用設定)を分離できるようにする。
    #   npz の出力先は共有してよい(タスクごとに別ファイル)。
    ap.add_argument("--state-dir", default="", help="CHOSEN.json と grasp_poses.json の置き場(既定 --out)")
    ap.add_argument("--shard", default="", help="i/n 形式。多様性順の並びを n 等分して i 番目だけ回す")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    logs = R / "work/logs/harvest"; logs.mkdir(parents=True, exist_ok=True)
    sd = Path(a.state_dir) if a.state_dir else out
    sd.mkdir(parents=True, exist_ok=True)
    gj = str(sd / "grasp_poses.json")
    chosen_path = sd / "CHOSEN.json"
    chosen = json.loads(chosen_path.read_text()) if chosen_path.exists() else {}

    tasks = [p.stem for p in sorted(Path(a.bddl_dir).glob("*.bddl"))
             if Path(a.init_dir, f"{p.stem}.pruned_init").exists()]
    # ★ 多様性順に並べ替える(2026-09-09)。アルファベット順だと同じシーンが固まって
    #   処理され、途中で止めると偏った集合が残る。シーン × 機構でラウンドロビンし、
    #   さらに同じ「掴む物体」が連続しないようにする。被覆で勝つ路線では
    #   「同型を 20 本」より「未登場のシーンを 1 本」の方が価値が高い。
    # ★ 被覆戦略への切り替え(2026-09-09 夜)。汎化でなく「覚えたタスクで点を取る」なら、
    #   優先すべきは **A 型**。公式配布 4 本は全部 A 型で、我々の A 生成器は公式タスクを
    #   init/goal レベルで完全再現できることを確認済み([[parc2026-t3-reverse-population]])。
    #   D/E は機構名からの推測にすぎないので後回し。
    #   A の中はシーンでラウンドロビン(途中で止めても場面が偏らない)。
    import collections as _c
    MECH_ORDER = {"A": 0, "C": 1, "E": 2, "D": 3}
    buckets = _c.defaultdict(list)
    for s in tasks:
        m = re.match(r"^([A-E])_((?:KITCHEN|LIVING_ROOM|STUDY)_SCENE\d+)_", s)
        buckets[(MECH_ORDER.get(m.group(1), 9) if m else 9,
                 m.group(2) if m else "?")].append(s)
    # ★ 機構を**出し切ってから**次へ(A を全部採ってから E/D)。
    #   機構の中はシーンのラウンドロビン(途中で止めても場面が偏らない)。
    order = []
    for mo in sorted({k[0] for k in buckets}):
        keys = sorted(k for k in buckets if k[0] == mo)
        r = 0
        while True:
            added = False
            for k in keys:
                if r < len(buckets[k]):
                    order.append(buckets[k][r]); added = True
            if not added:
                break
            r += 1
    tasks = order
    print(f"  A 優先 × シーンのラウンドロビン: {len(keys)} 束 / 先頭 = {tasks[0][:50] if tasks else '-'}", flush=True)
    if a.only:
        pats = [s.strip() for s in a.only.split(",") if s.strip()]
        tasks = [t for t in tasks if any(s in t for s in pats)]
    if a.shard:
        i, n = (int(x) for x in a.shard.split("/"))
        tasks = tasks[i - 1::n]      # ★ 多様性順の**飛び飛び**で取る。連続分割だと偏る
        print(f"  シャード {i}/{n}: {len(tasks)} タスク", flush=True)
    if a.limit:
        tasks = tasks[:a.limit]
    print(f"{len(tasks)} タスク / 候補 {len(CONFIGS)} 通り(HS_CONFIGS={os.environ.get('HS_CONFIGS','')})", flush=True)
    IMPOSSIBLE = impossible()

    base = ["--bddl-dir", a.bddl_dir, "--init-dir", a.init_dir,
            "--pool-human", a.pool_human, "--grasp-json", gj]
    t_start = time.time()
    globals()["IMPOSSIBLE"] = IMPOSSIBLE
    for i, task in enumerate(tasks, 1):
        if task in chosen and chosen[task].get("harvested"):
            print(f"[{i}/{len(tasks)}] 済み {task[:56]}", flush=True); continue
        if task in IMPOSSIBLE:
            print(f"[{i}/{len(tasks)}] 不可(幾何/速度) {task[:56]}", flush=True)
            chosen[task] = {"config": None, "harvested": False, "impossible": True}
            chosen_path.write_text(json.dumps(chosen, indent=2, ensure_ascii=False)); continue
        hit = None
        ladder = ladder_for(task) if os.environ.get("HS_CONFIGS") == "synth" else CONFIGS
        for cfg in ladder:
            name, extra = cfg[0], cfg[1]
            script = cfg[3] if len(cfg) > 3 else "work/rh_official.py"
            if len(cfg) > 2 and cfg[2] == "drop_grasp":
                drop_grasp(gj, task)
            ok, n, err = run(base + ["--tasks", task, "--inits", str(a.probe_inits),
                                     "--out", str(out), "--dry"] + extra,
                             logs / f"probe_{task[:80]}_{name}.log", script)
            tag = f"{ok}/{n}" if n else f"× {err[:60]}"
            print(f"[{i}/{len(tasks)}] {task[:52]:54} {name:8} {tag}", flush=True)
            if n and ok >= a.probe_pass:
                hit = cfg; break
        if hit is None:
            chosen[task] = {"config": None, "harvested": False}
            chosen_path.write_text(json.dumps(chosen, indent=2, ensure_ascii=False))
            continue
        name, extra = hit[0], hit[1]
        script = hit[3] if len(hit) > 3 else "work/rh_official.py"
        ok, n, err = run(base + ["--tasks", task, "--inits", str(a.inits),
                                 "--out", str(out)] + extra,
                         logs / f"harvest_{task[:80]}.log", script)
        chosen[task] = {"config": name, "harvested": bool(ok), "ok": ok, "n": n}
        chosen_path.write_text(json.dumps(chosen, indent=2, ensure_ascii=False))
        print(f"[{i}/{len(tasks)}] ★ {task[:52]:54} {name:8} 本採取 {ok}/{n} "
              f"(経過 {(time.time()-t_start)/60:.0f}分)", flush=True)

    done = [k for k, v in chosen.items() if v.get("harvested")]
    tot = sum(v.get("ok", 0) for v in chosen.values() if v.get("harvested"))
    print(f"\n★ 採取できた {len(done)}/{len(tasks)} タスク / 軌跡 {tot} 本")
    import collections
    print("  採用された設定:", dict(collections.Counter(
        v["config"] for v in chosen.values() if v.get("harvested"))))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
