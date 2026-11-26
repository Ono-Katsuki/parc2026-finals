#!/usr/bin/env python
"""★ 10/02 学習の前に、R1 の内部表現から「指示された物の位置」が読み出せるかを線形プローブで見る
(ユーザーの指示)。
R1(焼き込み・固定)に籠の 4 種類の手本のフレーム(画像 2 枚・指示・手先の姿勢)を入れ、行動の位置(プレースホルダ 56 個)の内部表現の平均を
最終層と中間層で取り出す。リッジ回帰で手先から見た物の位置(xyz)を当てる。
  A) 元のまま(orig)で学習 → 指示の差し替え(lswap)・置き場所の入れ替え(posX / posY)で試す。予測が「指示された物」と「場面の元の対象 X」のどちらに近いか
  B) 4 種類を混ぜて場面で分ける(7 場面で学習 → 3 場面で試す)
  C) 「Where is the 〇〇?」の質問プロンプトで、聞いた物(X と Y)の位置が読めるか(場面で分ける)
出力: work/lang_swap/probe_feats.npz(特徴)と標準出力の表"""
import argparse, json, re, sys, time
from pathlib import Path
import numpy as np
import torch
R = Path(__file__).resolve().parents[2]
SCENE_OTHER = {"alphabet_soup": "salad_dressing", "bbq_sauce": "chocolate_pudding", "butter": "tomato_sauce", "chocolate_pudding": "orange_juice",
               "cream_cheese": "alphabet_soup", "ketchup": "bbq_sauce", "milk": "cream_cheese", "orange_juice": "butter",
               "salad_dressing": "ketchup", "tomato_sauce": "milk"}


def ridge_fit(Xtr, Ytr, lam):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    Z = (Xtr - mu) / sd
    ym = Ytr.mean(0)
    K = Z @ Z.T
    alpha = np.linalg.solve(K + lam * np.eye(len(Z)), Ytr - ym)
    W = Z.T @ alpha
    return lambda X: ((X - mu) / sd) @ W + ym


def err_cm(P, Y):
    return float(np.linalg.norm(P - Y, axis=1).mean() * 100)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/tmp/r1model")
    ap.add_argument("--vendor", default=str(R / "finals_sub/vendor"))
    ap.add_argument("--pool", default=str(R / "work/pool_lang_swap"))
    ap.add_argument("--frames", default="0,15")
    ap.add_argument("--max-files", type=int, default=0)
    ap.add_argument("--layers", default="-1,16")
    ap.add_argument("--out", default=str(R / "work/lang_swap/probe_feats.npz"))
    ap.add_argument("--batch", type=int, default=2)
    a = ap.parse_args()
    sys.path.insert(0, a.vendor); sys.path.insert(0, str(R / "oft")); sys.path.insert(0, str(R / "work"))
    from transformers import AutoModelForVision2Seq, AutoProcessor
    from prismatic.models.projectors import ProprioProjector
    from prismatic.training.train_utils import get_current_action_mask, get_next_actions_mask
    from prismatic.vla.constants import ACTION_DIM, ACTION_TOKEN_BEGIN_IDX, IGNORE_INDEX, NUM_ACTIONS_CHUNK, STOP_INDEX
    import convert_data as cd
    import train_oft_sft as T
    dev = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    proc = AutoProcessor.from_pretrained(a.model, trust_remote_code=True)
    vla = AutoModelForVision2Seq.from_pretrained(a.model, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True, trust_remote_code=True).to(dev)
    vla.eval(); vla.vision_backbone.num_images_in_input = 2
    llm_dim = getattr(vla, "llm_dim", None) or vla.config.text_config.hidden_size
    NUM_PATCHES = vla.vision_backbone.get_num_patches() * 2 + 1
    pp = ProprioProjector(llm_dim=llm_dim, proprio_dim=8)
    sd = torch.load(f"{a.model}/proprio_projector--150000_checkpoint.pt", map_location="cpu", weights_only=False)
    pp.load_state_dict({k[7:] if k.startswith("module.") else k: v for k, v in sd.items()}); pp = pp.to(torch.bfloat16).to(dev)
    alo, ahi, plo, phi = cd.load_norm()
    tok = proc.tokenizer; N_ACT = ACTION_DIM * NUM_ACTIONS_CHUNK
    # ★ 10/03(ユーザーの指示): 行動の頭も読み、手本の行動との L1 をモード別に出す(指示の差し替えで下がれば言葉を使い始めた)
    from prismatic.models.action_heads import L1RegressionActionHead
    ah = L1RegressionActionHead(input_dim=llm_dim, hidden_dim=llm_dim, action_dim=7)
    _sd = torch.load(f"{a.model}/action_head--150000_checkpoint.pt", map_location="cpu", weights_only=False)
    ah.load_state_dict({k[7:] if k.startswith("module.") else k: v for k, v in _sd.items()}); ah = ah.to(torch.float32).to(dev).eval()
    layers = [int(x) for x in a.layers.split(",")]

    def feats(items):   # items: (front_jpg, wrist_jpg, state, prompt)
        pv, ids_list = [], []
        for fj, wj, st, pr in items:
            e1 = proc(pr, T.prepare(fj)); e2 = proc(pr, T.prepare(wj))
            pv.append(torch.cat([e1["pixel_values"], e2["pixel_values"]], dim=1)); ids_list.append(e1["input_ids"][0])
        ids_list = [t if t[-1].item() == 29871 else torch.cat([t, torch.tensor([29871], dtype=t.dtype)]) for t in ids_list]
        L = max(len(t) for t in ids_list); B = len(items)
        input_ids = torch.full((B, L + N_ACT + 1), tok.pad_token_id or 0, dtype=torch.long)
        attn = torch.zeros_like(input_ids); labels = torch.full_like(input_ids, IGNORE_INDEX)
        for b, t in enumerate(ids_list):
            n = len(t); input_ids[b, :n] = t; input_ids[b, n:n + N_ACT] = 1; input_ids[b, n + N_ACT] = STOP_INDEX
            attn[b, :n + N_ACT + 1] = 1; labels[b, n:n + N_ACT] = ACTION_TOKEN_BEGIN_IDX + 1; labels[b, n + N_ACT] = STOP_INDEX
        prop = torch.tensor(np.stack([cd.proprio_env_to_oft(st, plo, phi) for _, _, st, _ in items]), dtype=torch.bfloat16)
        with torch.no_grad(), torch.autocast(dev if dev != "cpu" else "cpu", dtype=torch.bfloat16):
            out = vla(input_ids=input_ids.to(dev), attention_mask=attn.to(dev), pixel_values=torch.cat(pv, 0).to(dev, torch.bfloat16),
                      labels=labels.to(dev), output_hidden_states=True, proprio=prop.to(dev), proprio_projector=pp)
        gt = labels[:, 1:].to(dev); m = get_current_action_mask(gt) | get_next_actions_mask(gt)
        res = []
        for ly in layers:
            h = out.hidden_states[ly][:, NUM_PATCHES:-1]
            res.append(h[m].reshape(B, N_ACT, -1).float().mean(1).cpu().numpy())
        with torch.no_grad():
            pa = ah.predict_action(out.hidden_states[-1][:, NUM_PATCHES:-1][m].reshape(B, N_ACT, -1).float()).float().cpu().numpy()
        del out, h
        if dev == "mps":   # ★ MPS は解放済みのブロックを抱え込み、長さの違うプロンプトで断片化して 24GB を使い切った(10/02、11 秒/件まで落ちた)
            torch.mps.empty_cache()
        return np.stack(res, 1), pa   # B × 層 × llm_dim、B × 8 × 7(正規化した行動)

    files = sorted(Path(a.pool).glob("*.npz"))
    if a.max_files:
        files = files[: a.max_files]
    frames = [int(x) for x in a.frames.split(",")]
    rows, items = [], []
    for f in files:
        d = np.load(f, allow_pickle=True); m = json.loads(str(d["meta"]))
        mm = re.search(r"__(lorig|lswap|lposX|lposY)_", m["task_id"])
        if not mm or "objpos_0" not in d.files:
            continue
        mode = {"lorig": "orig", "lswap": "lswap", "lposX": "posX", "lposY": "posY"}[mm.group(1)]
        x = re.match(r"pick_up_the_(\w+?)_and_place_it_in_the_basket", m["scene_task"]).group(1); y = SCENE_OTHER[x]
        names = m["objnames"]; op = np.asarray(d["objpos_0"], np.float32); st = np.asarray(d["state_0"], np.float32)
        fr = cd.jpeg_list(d["front_0"]); wr = cd.jpeg_list(d["wrist_0"])
        tgt = m["target_obj"]
        for t in frames:
            if t >= min(len(fr), len(op), len(st)):
                continue
            rel = {n: op[t, names.index(n)] - st[t, :3] for n in names}
            base = {"scene": x, "mode": mode, "t": t, "X": rel[f"{x}_1"], "Y": rel[f"{y}_1"], "instr": rel[tgt], "variant": m["scene_task"]}
            _ac = np.asarray(d["action_0"], np.float32); _ix = [min(t + k, len(_ac) - 1) for k in range(NUM_ACTIONS_CHUNK)]
            rows.append({**base, "kind": "act", "gt": cd.action_env_to_oft(_ac[_ix], alo, ahi).astype(np.float32)}); items.append((fr[t], wr[t], st[t], f"In: What action should the robot take to {m['instruction'].lower()}?\nOut:"))
            if t == frames[0] and mode in ("orig", "posX"):   # 質問は 2 つの置き場所の組み合わせが違う 2 モードだけ(数を抑える)
                for q, nm in (("qX", x), ("qY", y)):
                    rows.append({**base, "kind": q}); items.append((fr[t], wr[t], st[t], f"In: Where is the {nm.replace('_', ' ')}?\nOut:"))
    print(f"フレーム {len(rows)}(ファイル {len(files)})、層 {layers}、device {dev}", flush=True)
    F = []; PA = []; t0 = time.time()
    for i in range(0, len(items), a.batch):
        _f, _pa = feats(items[i:i + a.batch]); F.append(_f); PA.append(_pa)
        if (i // a.batch) % 25 == 0:
            print(f"  {i + len(items[i:i + a.batch])}/{len(items)} {(time.time() - t0) / (i + a.batch):.2f}秒/件", flush=True)
    F = np.concatenate(F, 0); PA = np.concatenate(PA, 0)
    meta = [{k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in r.items()} for r in rows]
    np.savez_compressed(a.out, feats=F, meta=json.dumps(meta), layers=np.array(layers), pred_act=PA)
    report_act(PA, rows)   # 先に(少ないファイルの試しでも出るように)
    report(F, rows, layers)
    return 0


def report_act(PA, rows):
    """★ 10/03 D) 手本の行動との L1(正規化した行動、8 步の平均)。学習の損失と同じ尺度。並進(xyz)は物へ向かう向きを強く反映する"""
    print("\nD) 手本の行動との L1(持ち出した 10 変種、学習の損失と同じ尺度)。指示の差し替え(lswap)が元(orig)に近づけば言葉を使っている")
    for md in ("orig", "lswap", "posX", "posY"):
        idx = [i for i, r in enumerate(rows) if r["kind"] == "act" and r["mode"] == md]
        if not idx:
            continue
        G = np.stack([np.asarray(rows[i]["gt"], np.float32) for i in idx]); P = PA[idx]
        print(f"   {md:6s} n={len(idx):4d}  L1 全体 {np.abs(P - G).mean():.4f}  並進 xyz {np.abs(P[..., :3] - G[..., :3]).mean():.4f}")


def report(F, rows, layers):
    scenes = sorted({r["scene"] for r in rows}); test_sc = set(scenes[::3])   # 場面の 1/3 を試験に
    A = lambda key, idx: np.stack([rows[i][key] for i in idx])
    for li, ly in enumerate(layers):
        X = F[:, li, :]
        print(f"\n===== 層 {ly} =====")
        act = [i for i, r in enumerate(rows) if r["kind"] == "act"]
        # A) orig で学習 → 各モードで試す(場面は分けない: 同じ場面で指示/置き場所だけ違うときに予測が動くかを見る)
        tr = [i for i in act if rows[i]["mode"] == "orig"]
        best = None
        for lam in (1.0, 10.0, 100.0, 1000.0):
            trs = [i for i in tr if rows[i]["scene"] not in test_sc]; vas = [i for i in tr if rows[i]["scene"] in test_sc]
            e = err_cm(ridge_fit(X[trs], A("instr", trs), lam)(X[vas]), A("instr", vas))
            best = (e, lam) if best is None or e < best[0] else best
        lam = best[1]; f = ridge_fit(X[tr], A("instr", tr), lam)
        print(f"A) 元のままで学習(λ={lam:g}、場面を分けた検証 {best[0]:.1f}cm)→ 各モード: 予測と「指示された物」/「元の対象 X」の距離(cm)")
        for md in ("orig", "lswap", "posX", "posY"):
            idx = [i for i in act if rows[i]["mode"] == md]
            if not idx:
                continue
            P = f(X[idx])
            print(f"   {md:6s} n={len(idx):4d}  指示された物 {err_cm(P, A('instr', idx)):5.1f}  元の対象 X {err_cm(P, A('X', idx)):5.1f}  もう一方 Y {err_cm(P, A('Y', idx)):5.1f}")
        # B) 4 種類を混ぜて場面で分ける
        trB = [i for i in act if rows[i]["scene"] not in test_sc]; teB = [i for i in act if rows[i]["scene"] in test_sc]
        fB = ridge_fit(X[trB], A("instr", trB), lam)
        print(f"B) 4 種類を混ぜ、場面で分ける(試験 {sorted(test_sc)}): ")
        for md in ("orig", "lswap", "posX", "posY"):
            idx = [i for i in teB if rows[i]["mode"] == md]
            if idx:
                P = fB(X[idx])
                print(f"   {md:6s} n={len(idx):4d}  指示された物 {err_cm(P, A('instr', idx)):5.1f}  元の対象 X {err_cm(P, A('X', idx)):5.1f}  (平均を答えたとき {err_cm(np.repeat(A('instr', trB).mean(0, keepdims=True), len(idx), 0), A('instr', idx)):5.1f})")
        # C) 質問プロンプト(聞いた物の位置)
        q = [i for i, r in enumerate(rows) if r["kind"] in ("qX", "qY")]
        if q:
            tgtq = lambda idx: np.stack([rows[i]["X"] if rows[i]["kind"] == "qX" else rows[i]["Y"] for i in idx])
            trC = [i for i in q if rows[i]["scene"] not in test_sc]; teC = [i for i in q if rows[i]["scene"] in test_sc]
            fC = ridge_fit(X[trC], tgtq(trC), lam)
            P = fC(X[teC])
            other = np.stack([rows[i]["Y"] if rows[i]["kind"] == "qX" else rows[i]["X"] for i in teC])
            print(f"C) 「Where is the 〇〇?」(場面で分ける、n={len(teC)}): 聞いた物 {err_cm(P, tgtq(teC)):5.1f}  聞いていない方 {err_cm(P, other):5.1f}")


if __name__ == "__main__":
    sys.exit(main())
