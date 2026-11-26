#!/usr/bin/env python
"""★ 10/05 先生の成功例 → 学習データ(ユーザーの指示)。
  work/pool_teacher_sft/<名前>.npz : collect_dpo と同じ形(front_0 / wrist_0 / state_0 / action_0 + meta.episodes)。先生が動かした区間だけ
      (引き継いだ時点 t0 以降。R1 の失敗した前半は入れない)。make_mix を通さず r2tsft の teacher グループ(stride 2)に繋ぐ。
  work/dpo_pairs/teacher_pairs_v1.json : 同じファイルの 0 / 8 / 16 / 24 step 目の場面で「先生の次の 8 step ≻ 参照(R1)の出力」(--dpo-loser ref 専用。
      l と w が同じファイル)。src = 元の R1 の 1 本(検証の分け方)。
  ./venv/bin/python work/teacher/build_teacher_sft.py --dirs work/teacher/v1_full
"""
from __future__ import annotations
import argparse, glob, io, json, sys
from collections import Counter
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parents[2]
_ST = json.load(open(R / "work/f5rep27000_srv/model_weights/policy/dataset_statistics.json"))["libero_spatial"]["action"]   # 4 スイート共通の統計
_ZCAP, _LCAP = {}, {}
_MU = np.array(_ST["mean"][:6], np.float64); _SD = np.array(_ST["std"][:6], np.float64)


def _caps():
    """基タスクごとの上限: 人手デモの 1 本あたり最大 |z| の 99% 点(最低 5)と、R1 自身の成功例の step の中央値 × 1.5(最低 250)"""
    zc, lc, steps = {}, {}, {}
    for f in glob.glob(str(R / "work/teacher/hphase/*.npz")):
        z = np.load(f, allow_pickle=True)
        mx = [float(np.abs((np.asarray(z[k], np.float64)[:, :6] - _MU) / _SD).max()) for k in z.files if k.startswith("act_")]
        if mx:
            zc[Path(f).stem] = max(5.0, float(np.percentile(mx, 99)))
    for pool in ("pool_mac_t12", "pool_mac_t12_rb", "pool_mac_t12_deep"):
        for f in glob.glob(str(R / "work" / pool / "*.npz")):
            if f.endswith(".objpos.npz"):
                continue
            try:
                m = json.loads(str(np.load(f, allow_pickle=True)["meta"].item()))
            except Exception:
                continue
            st_ = stem_for(m["task_id"]) or m["task_id"]
            steps.setdefault(st_, []).extend(int(e.get("steps", 0)) for e in m["episodes"] if e.get("success"))
    for st_, v in steps.items():
        if len(v) >= 5:
            lc[st_] = max(250, int(1.5 * float(np.median(v))))
    return zc, lc
sys.path.insert(0, str(Path(__file__).resolve().parent))
from tv1_common import stem_for  # noqa: E402
from PIL import Image  # noqa: E402
sys.path.insert(0, str(R / "oft"))
from convert_data import jpeg_list  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dirs", default="work/teacher/v1_full")
    ap.add_argument("--out-pool", default=str(R / "work/pool_teacher_sft"))
    ap.add_argument("--out-pairs", default=str(R / "work/dpo_pairs/teacher_pairs_v1.json"))
    ap.add_argument("--path-ks", default="0,8,16,24")
    a = ap.parse_args()
    global _ZCAP, _LCAP
    _ZCAP, _LCAP = _caps()
    print(f"基タスクごとの上限: |z| は 5 を超えるもの {sum(1 for v in _ZCAP.values() if v > 5)} 基、長さは 250 を超えるもの {sum(1 for v in _LCAP.values() if v > 250)} 基", flush=True)
    out = Path(a.out_pool); out.mkdir(parents=True, exist_ok=True)
    for f in out.glob("*.npz"):
        f.unlink()
    ks = [int(x) for x in a.path_ks.split(",")]
    pairs = []; per_stem = Counter(); n_fr = 0; bad = Counter(); src_meta = {}
    files = []
    for d in a.dirs.split(","):
        files += sorted(f for f in glob.glob(str(R / d / "*.npz")) if "/FAIL_" not in f)
    # ★ 10/06 同じ R1 の失敗から作った手本どうしで、掴む直前の近づく方位が割れているものを外す(ユーザーの指示)。
    #   深さを変えた引き継ぎで、R1 の手先が少し進むと別の人手デモに切り替わり、ほぼ同じ場面に逆向きの答えを教えていた(複数ある失敗の 20% で 90° 超)。
    #   失敗ごとに近づく方位の円平均から 90° を超えて外れた手本を外す(先生と R1 の向きの違いは直し方そのものなので残す)
    def _approach_az(st_, ac_):
        g_ = np.asarray(ac_)[:, 6] > 0
        cl_ = [t for t in range(1, len(g_)) if g_[t] and not g_[t - 1]]
        if not cl_ or cl_[0] < 12:
            return None
        d_ = np.asarray(st_)[cl_[0], :3] - np.asarray(st_)[cl_[0] - 10, :3]
        if float(np.hypot(d_[0], d_[1])) < 0.01:
            return None   # ほぼ真上から = 方位が決まらない
        return float(np.degrees(np.arctan2(d_[1], d_[0])))
    by_src = {}
    for f in files:
        z = np.load(f, allow_pickle=True); m = json.loads(str(z["meta"]))
        if not m.get("teacher_ok", True):
            continue
        az = _approach_az(z["teacher_state"], z["teacher_action"])
        if az is not None:
            by_src.setdefault((m["pool"], m["file"], int(m["ep"])), []).append((f, az))
    drop_dir = set()
    for v in by_src.values():
        if len(v) < 2:
            continue
        r_ = np.radians([x[1] for x in v]); mu_ = np.degrees(np.arctan2(np.sin(r_).mean(), np.cos(r_).mean()))
        for f, az in v:
            if abs((az - mu_ + 180) % 360 - 180) > 90:
                drop_dir.add(f)
    files = [f for f in files if f not in drop_dir]
    print(f"同じ失敗の手本で近づく方位が割れたもの(円平均から 90° 超)を外した: {len(drop_dir)} 本", flush=True)
    for f in files:
        z = np.load(f, allow_pickle=True); m = json.loads(str(z["meta"]))
        if not m.get("teacher_ok", True):
            continue
        ta = np.asarray(z["teacher_action"], np.float32); ts = np.asarray(z["teacher_state"], np.float32)
        fr, wr = z["teacher_front"], z["teacher_wrist"]
        if len(ta) < 12 or not np.all(np.isfinite(ta)) or np.abs(ta[:, :6]).max() > 1.0 + 1e-6 or not np.all(np.isin(np.round(ta[:, 6], 3), [-1.0, 1.0])):
            bad["行動の値"] += 1; continue
        # ★ 10/06 採用の条件を R1 の学習データと揃える(ユーザーの指示、feedback-no-data-compromise: 5σ・250 step 超の遅いデモは使わない)
        # ★ 10/06 ユーザーの指示: 一律の 5σ・250 はワインボトルを棚に(人手も 99% 点 8.9σ)で 99%、
        #   2 段階の長いタスク(SCENE6 マグとプリン)で 53% を消していた → 基タスクごと: 5σ は「同じ基タスクの人手デモの 1 本あたり最大 |z| の 99% 点(最低 5)」、
        #   長さは「同じ基タスクの R1 自身の成功例の step の中央値 × 1.5(最低 250)」
        _stem = stem_for(m["task_id"]) or m["task_id"]
        if float(np.abs((ta[:, :6].astype(np.float64) - _MU) / _SD).max()) > _ZCAP.get(_stem, 5.0):
            bad["人手の範囲を超える |z|"] += 1; continue
        if len(ta) > _LCAP.get(_stem, 250):
            bad["遅い(R1 の中央値 × 1.5 超)"] += 1; continue
        # ★ 10/05 真っ黒な照明の変種は外す(物差し・人手再生と同じ「前の画像の画素平均 < 10」。学ぶ側は画像から何も読めない)
        if float(np.asarray(Image.open(io.BytesIO(jpeg_list(fr)[0])).convert("RGB"), np.float32).mean()) < 10.0:
            bad["真っ黒(明るさ<10)"] += 1; continue
        key = (m["pool"], m["file"])
        if key not in src_meta:
            sm = np.load(R / "work" / m["pool"] / m["file"], allow_pickle=True)["meta"]
            src_meta[key] = json.loads(str(sm.item() if sm.shape == () else sm))
        sm = src_meta[key]
        run = Path(f).parent.name
        name = f"{run}__{Path(f).stem}.npz"
        meta = {"task_id": m["task_id"], "category": m.get("category"), "instruction": sm.get("instruction", ""),
                "src": [m["pool"], m["file"], int(m["ep"])], "t0": int(m["t0"]), "back": m.get("back"), "teacher": m.get("teacher", "v0"),
                "speed": m.get("speed"), "phases": m.get("phases"), "r1": m.get("r1"), "margin": m.get("margin"),
                "episodes": [{"seed": 0, "success": True, "collided": False, "steps": int(len(ta)), "teacher": True}]}
        np.savez_compressed(out / name, meta=json.dumps(meta, ensure_ascii=False), front_0=fr, wrist_0=wr, state_0=ts, action_0=ta)
        s = stem_for(m["task_id"]) or m["task_id"]
        per_stem[s] += 1; n_fr += len(ta)
        for k in ks:
            if k + 8 <= len(ta):
                pairs.append({"task": m["task_id"], "cat": m.get("category"), "r1": m.get("r1"), "path_k": k,
                              "src": [m["pool"], m["file"], int(m["ep"])],
                              "l": ["pool_teacher_sft", name, 0, k], "w": ["pool_teacher_sft", name, 0, k]})
    Path(a.out_pairs).write_text(json.dumps(pairs, ensure_ascii=False))
    print(f"先生の成功例 {sum(per_stem.values())} 本({n_fr:,} フレーム、除いた {dict(bad)})→ {out}")
    print(f"DPO の組 {len(pairs)}(K={ks}、負け側は ref 専用)→ {a.out_pairs}")
    print(f"基タスク {len(per_stem)}:")
    for s, v in per_stem.most_common():
        print(f"  {v:4d} {s[:80]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
