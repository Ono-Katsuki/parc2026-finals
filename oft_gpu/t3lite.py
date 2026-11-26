#!/usr/bin/env python3
"""★ 11/02 T3 の小さいモデル(PAI の「軽い手」の T3 版)。ユーザーの指示。
  固定した DINOv2-small(正面・手首の CLS + パッチ平均 = 768 × 2)+ 固定した Qwen2.5-0.5B の途中の層の平均(指示文、896)+ 状態 8 次元
  → 8 step 分の行動(8 × 7)を出す MLP。暗記版の π と違い、指示文を言葉の特徴として受け取るので、組み合わせ・言い換えに寄せられるかを見る。
  記録 records/2026-10-30/r3x.md「11/02 小さいモデル」。

  feats: T3 の手本(既定 /work/mix_r3_r3t3m2 の t3grid・t3r2・t3lang)を stride で間引いて特徴に → OUT/feats.pt
  train: 頭を学習 → OUT/head.pt(入力の標準化の統計込み)
  serve: π のサーバと同じ口(/health・/reset・/act)。8 step ごとに推論し、その間は貯めた行動を返す

  画像はデータの並び(環境の生の向き)のまま使う。サーバも観測の画像をそのまま使う(反転しない)。
  usage: python t3lite.py feats|train|serve [--out /work/t3lite] [--port 8670]
"""
import argparse
import io
import json
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

DINO = "facebook/dinov2-small"
QWEN = "Qwen/Qwen2.5-0.5B"
QWEN_LAYER = 12
CHUNK = 8
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def quat2axisangle(q):
    q = np.asarray(q, np.float64)
    w = float(np.clip(q[3], -1.0, 1.0))
    den = math.sqrt(max(1.0 - w * w, 0.0))
    if den < 1e-8:
        return np.zeros(3, np.float32)
    return (q[:3] * 2.0 * math.acos(w) / den).astype(np.float32)


def state8(st9):
    st9 = np.asarray(st9, np.float32)
    return np.concatenate([st9[:3], quat2axisangle(st9[3:7]), st9[7:9]]).astype(np.float32)


def _frames(arr, keep):
    from PIL import Image
    keep = set(keep)
    out = {}
    if getattr(arr, "dtype", None) == object:
        for i in keep:
            if i < len(arr):
                out[i] = np.asarray(Image.open(io.BytesIO(bytes(arr[i]))).convert("RGB"))
        return out
    raw = arr.tobytes(); off = 0; i = 0
    while off < len(raw):
        n = int.from_bytes(raw[off:off + 4], "little"); off += 4
        if i in keep:
            out[i] = np.asarray(Image.open(io.BytesIO(raw[off:off + n])).convert("RGB"))
        off += n; i += 1
    return out


def _load_one(args):
    f, ei, stride, fix = args
    try:
        d = np.load(f, allow_pickle=True)
        m = json.loads(str(d["meta"]))
        st, ac = d[f"state_{ei}"], d[f"action_{ei}"]
        T = len(st)
        keep = list(range(0, T, stride))
        fr, wr = _frames(d[f"front_{ei}"], keep), _frames(d[f"wrist_{ei}"], keep)
        keep = [i for i in keep if i in fr and i in wr]
        ins = m.get("instruction", "")
        ins = fix.get(ins, ins)
        S = np.stack([state8(st[i]) for i in keep])
        A = []
        for i in keep:
            a = ac[i:i + CHUNK]
            if len(a) < CHUNK:
                a = np.concatenate([a, np.repeat(a[-1:], CHUNK - len(a), axis=0)])
            A.append(a)
        return (np.stack([fr[i] for i in keep]), np.stack([wr[i] for i in keep]), S, np.stack(A).astype(np.float32), ins, m.get("task_id", ""))
    except Exception as e:  # noqa: BLE001
        return None


def pick_dev():
    """★ 11/03 Mac(MPS)でも動かす。box は cuda"""
    import torch
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class Enc:
    """★ 11/03 文のモデルは選べる(--qwen・--qwen-layer)。Qwen3.5 系(ユーザーの指示→ 3.8 は 27B 以上しか無く、同じ作りの小型 Qwen3.5-0.8B)は
    画像・文のモデルなので AutoModelForImageTextToText で読み .model.language_model を使う(AutoModel だと言語部分の重みが入らず乱数になる)。
    text=False なら画像だけ(特徴の抽出は画像だけで、文の特徴は学習のときに取る)"""
    def __init__(self, dev, qwen=QWEN, layer=QWEN_LAYER, text=True, image=True, img_size=224, img_feat="clsmean"):
        import torch
        from transformers import AutoConfig, AutoModel, AutoTokenizer
        self.t = torch; self.dev = dev; self.layer = layer; self.img_size = img_size; self.img_feat = img_feat
        if image:
            self.dino = AutoModel.from_pretrained(DINO).to(dev).half().eval()
        if text:
            self.tok = AutoTokenizer.from_pretrained(qwen)
            kw = {"dtype": torch.float16}
            if hasattr(AutoConfig.from_pretrained(qwen), "text_config"):
                from transformers import AutoModelForImageTextToText
                self.qwen = AutoModelForImageTextToText.from_pretrained(qwen, **kw).model.language_model.to(dev).eval()
            else:
                self.qwen = AutoModel.from_pretrained(qwen, **kw).to(dev).eval()

    def img(self, x):  # x: (B, H, W, 3) uint8(学習もサーバも同じこの関数で img_size に揃える)。★ 11/03 手本は 128² なので 126(9×9 パッチ)が 224 の 3.6 倍速い
        t = self.t
        with t.no_grad():
            z = t.as_tensor(np.ascontiguousarray(x), device=self.dev).float() / 255.0
            z = (z - t.as_tensor(MEAN, device=self.dev)) / t.as_tensor(STD, device=self.dev)
            z = t.nn.functional.interpolate(z.permute(0, 3, 1, 2), size=(self.img_size, self.img_size), mode="bilinear", align_corners=False).half()
            h = self.dino(pixel_values=z).last_hidden_state
            if self.img_feat == "grid3":   # ★ 11/03 平均は物体の位置を捨てる → パッチを 3×3 に平均して位置を残す(CLS + 9 マス)
                g = int(round(math.sqrt(h.shape[1] - 1)))
                P = h[:, 1:].reshape(len(h), g, g, -1).permute(0, 3, 1, 2).float()
                P = t.nn.functional.adaptive_avg_pool2d(P, 3).flatten(2).transpose(1, 2).flatten(1)
                return t.cat([h[:, 0].float(), P], 1).cpu().numpy()
            return t.cat([h[:, 0], h[:, 1:].mean(1)], 1).float().cpu().numpy()

    def text_tokens(self, s):   # (トークン数, 次元)。★ 11/03 前は層の番号に定数 QWEN_LAYER を使い --qwen-layer が効いていなかった
        t = self.t
        with t.no_grad():
            ids = self.tok(s or "do the task", return_tensors="pt").to(self.dev)   # ★ 11/04 T2 の手本に指示文が空のものがある
            out = self.qwen(**ids, output_hidden_states=True)
            return out.hidden_states[self.layer][0].float().cpu().numpy()

    def text(self, s):
        return self.text_tokens(s).mean(0)


def build_items(a):
    """(file, idx, stride) の一覧。配合の SELECT.json で選ばれたものだけ(無ければ全部)。stride = --stride × GROUPS.json の群の間引き。
    ★ 11/03 特徴の ep(= この一覧の番号)と目標の位置(goals)を同じ順に揃えるため関数に"""
    items = []
    gs = json.loads((Path(a.mix) / "GROUPS.json").read_text()) if (Path(a.mix) / "GROUPS.json").is_file() else {}
    for g in a.groups.split(","):
        gd = Path(a.mix) / g
        st_g = a.stride * int(gs.get(g, 1))
        sel = json.loads((gd / "SELECT.json").read_text()) if (gd / "SELECT.json").is_file() else None
        for f in sorted(gd.glob("*.npz")):
            if f.name.endswith(".objpos.npz"):
                continue
            if sel is not None:
                items += [(str(f), int(i), st_g) for i, mult in sorted(sel.get(f.name, {}).items()) if mult]
            else:
                n = len(json.loads(str(np.load(f, allow_pickle=True)["meta"])).get("episodes", [0]))
                items += [(str(f), i, st_g) for i in range(n)]
    if a.limit:
        items = items[:a.limit]
    return items


def cmd_feats(a):
    import torch
    from concurrent.futures import FIRST_COMPLETED, wait
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    fix = {}
    if a.instr_fix and Path(a.instr_fix).exists():
        fix = json.load(open(a.instr_fix))
    items = build_items(a)
    print(f"手本 {len(items)} 本(stride {a.stride}・読み手 {a.workers})", flush=True)
    enc = Enc(pick_dev(), text=False, img_size=a.img_size, img_feat=a.img_feat)
    # ★ 11/03 grid3 は 1 コマ 3,840 次元 × 2 → 一覧に溜めて最後に結合すると 365k コマで RAM が尽き 0 バイトで落ちた
    #   → 画像の特徴は来た順に .bin へ追記し、最後に小さい本体(状態・行動・索引と形)だけ torch.save。読む側は np.memmap
    fbin = open(out / (a.feats + ".ff.bin"), "wb"); wbin = open(out / (a.feats + ".fw.bin"), "wb"); dimg1 = None
    SS, AA, TI, EP = [], [], [], []
    texts = {}
    # ★ ex.map は全件を先に投げ、主プロセスより速く復号した画像が溜まる(11/02 に box のメモリを食い尽くした)→ 投入中は読み手の 2 倍まで
    with ProcessPoolExecutor(a.workers) as ex:
        it = iter(enumerate(items)); live = {}; done_n = 0
        def fill():
            while len(live) < 2 * a.workers:
                try:
                    k, (f, ei, st_i) = next(it)
                except StopIteration:
                    return
                live[ex.submit(_load_one, (f, ei, st_i, fix))] = k
        fill()
        while live:
            fin, _ = wait(list(live), return_when=FIRST_COMPLETED)
            for fu in fin:
                k = live.pop(fu); r = fu.result(); done_n += 1
                if r is None:
                    continue
                fr, wr, S, A, ins, task = r
                ff = np.concatenate([enc.img(fr[j:j + 256]) for j in range(0, len(fr), 256)])
                fw = np.concatenate([enc.img(wr[j:j + 256]) for j in range(0, len(wr), 256)])
                if ins not in texts:
                    texts[ins] = len(texts)
                fbin.write(np.ascontiguousarray(ff, np.float16).tobytes()); wbin.write(np.ascontiguousarray(fw, np.float16).tobytes()); dimg1 = ff.shape[1]
                SS.append(S); AA.append(A)
                TI.append(np.full(len(S), texts[ins], np.int32)); EP.append(np.full(len(S), k, np.int32))
                if done_n % 500 == 0:
                    print(f"  {done_n}/{len(items)} 本・フレーム {sum(len(x) for x in SS)}", flush=True)
            fill()
    fbin.close(); wbin.close()
    torch.save({"ff_bin": a.feats + ".ff.bin", "fw_bin": a.feats + ".fw.bin", "dimg1": dimg1, "s": np.concatenate(SS), "a": np.concatenate(AA),
                "ti": np.concatenate(TI), "ep": np.concatenate(EP), "texts": list(texts), "img_size": a.img_size, "img_feat": a.img_feat}, out / a.feats)
    print(f"FEATS_DONE フレーム {sum(len(x) for x in SS)}・指示文 {len(texts)}", flush=True)


def state_mask(d_in, keep, dev):
    """★ 11/03 入力の最後の 8 次元が状態(位置 3・回転 3・グリッパ 2)。all = そのまま、grip = グリッパだけ、none = 全部 0(標準化後なので平均の値)。
    仮説: 学習外の課題で物体へ寄らないのは、手先の位置に頼って課題ごとの動きを覚えているから → 位置を隠して画像に頼らせる"""
    import torch
    m = torch.ones(d_in, device=dev)
    if keep == "grip":
        m[-8:-2] = 0
    elif keep == "none":
        m[-8:] = 0
    return m


def _goal_one(args):
    """手本 1 本の各コマの目標の位置: 初めてグリッパを閉じる手より前は「閉じた場所」(掴む物)、後は「次に開いた場所」(置き場所)。手先の位置で。"""
    f, ei, stride = args
    try:
        d = np.load(f, allow_pickle=True)
        st, ac = np.asarray(d[f"state_{ei}"], np.float32), np.asarray(d[f"action_{ei}"], np.float32)
        cl = np.where(ac[:, 6] > 0)[0]
        if not len(cl):
            return None
        c = int(cl[0]); op = np.where(ac[c:, 6] < 0)[0]; o = c + int(op[0]) if len(op) else len(st) - 1
        g, pl = st[c, :3], st[o, :3]
        return np.stack([g if i < c else pl for i in range(0, len(st), stride)]).astype(np.float32)
    except Exception:  # noqa: BLE001
        return None


def cmd_goals(a):
    """★ 11/03 ユーザーの指示→ 先に上限を測る: 掴む物・置き場所の本当の位置を教えたら学習外の課題で寄れるか。
    特徴の行と同じ順(ep = build_items の番号、コマは stride ごと)に目標の位置を並べ <feats>.goals.npy へ。行数が合わない手本は NaN"""
    import torch
    out = Path(a.out)
    D = torch.load(out / a.feats, weights_only=False, map_location="cpu")
    ep = np.asarray(D["ep"]); items = build_items(a)
    cnt = np.bincount(ep, minlength=len(items))
    G = np.full((len(ep), 3), np.nan, np.float32)
    order = np.argsort(ep, kind="stable")   # 手本は終わった順に並ぶ(ep は昇順でない)。同じ ep の中はコマ順
    start = np.concatenate([[0], np.cumsum(cnt)[:-1]])
    with ProcessPoolExecutor(a.workers) as ex:
        res = list(ex.map(_goal_one, items, chunksize=32))
    ok = bad = 0
    for k, r in enumerate(res):
        if cnt[k] == 0:
            continue
        if r is not None and len(r) == cnt[k]:
            G[order[start[k]:start[k] + cnt[k]]] = r; ok += 1
        else:
            bad += 1
    np.save(out / (a.feats + ".goals.npy"), G)
    print(f"GOALS_DONE 手本 {ok} 本・合わない {bad} 本・行 {len(G)}・NaN {int(np.isnan(G[:, 0]).sum())}", flush=True)


def make_head(d_in, h=1024):
    import torch.nn as nn
    return nn.Sequential(nn.Linear(d_in, h), nn.GELU(), nn.Dropout(0.1), nn.Linear(h, h), nn.GELU(), nn.Dropout(0.1), nn.Linear(h, CHUNK * 7))


def make_pool(d, n_q):
    """★ 11/03 ユーザーの指示→ Qwen は固定のまま、トークンの特徴に学ぶ注目(問い n_q 本)を足す(--text-pool attn)。
    問いは 0 から始める = 最初は平均と同じ。出力は [平均, 問いごとの重み付き和] を LayerNorm。Qwen 本体を学習すると数百の指示文を丸暗記しやすいので触らない"""
    import torch
    import torch.nn as nn

    class AttnPool(nn.Module):
        def __init__(self):
            super().__init__()
            self.q = nn.Parameter(torch.zeros(n_q, d))
            self.ln = nn.LayerNorm(d * (n_q + 1))

        def forward(self, T, M):   # T (B, L, D) 標準化済みのトークン、M (B, L) 有効
            sc = torch.einsum("bld,qd->bql", T, self.q) / math.sqrt(T.shape[-1])
            sc = sc.masked_fill(~M[:, None, :], -1e4)
            P = torch.einsum("bql,bld->bqd", sc.softmax(-1), T)
            mean = (T * M[..., None]).sum(1) / M.sum(1, keepdim=True).clamp_min(1)
            return self.ln(torch.cat([mean, P.flatten(1)], 1))
    return AttnPool()


def cmd_train(a):
    import torch
    out = Path(a.out)
    dev = pick_dev()
    D = torch.load(out / a.feats, weights_only=False, map_location="cpu")
    if "ff_bin" in D:   # 追記形式(11/03 以降)
        nfr = len(D["s"])
        D["ff"] = np.memmap(out / D["ff_bin"], np.float16, "r", shape=(nfr, D["dimg1"]))
        D["fw"] = np.memmap(out / D["fw_bin"], np.float16, "r", shape=(nfr, D["dimg1"]))
    N = len(D["ff"])
    tenc = Enc(dev, qwen=a.qwen, layer=a.qwen_layer, image=False)   # 文の特徴はここで(指示文の種類ぶんだけ)
    toks = [tenc.text_tokens(s) for s in D["texts"]]; del tenc
    D["text"] = np.stack([x.mean(0) for x in toks])
    print(f"文の特徴 {a.qwen} 層 {a.qwen_layer}: {D['text'].shape}・まとめ方 {a.text_pool}", flush=True)
    attn = a.text_pool == "attn"
    if attn:   # トークンを次元ごとに標準化(全トークンで)して (指示文, 最長, 次元) に詰める
        allt = np.concatenate(toks).astype(np.float64); tmu = allt.mean(0); tsd = allt.std(0) + 1e-6
        Lm = max(len(x) for x in toks); Dt = toks[0].shape[1]
        TTn = np.zeros((len(toks), Lm, Dt), np.float32); MMn = np.zeros((len(toks), Lm), bool)
        for k, x in enumerate(toks):
            TTn[k, :len(x)] = (x - tmu) / tsd; MMn[k, :len(x)] = True
        TT = torch.as_tensor(TTn).to(dev); MM = torch.as_tensor(MMn).to(dev)

    def np_stats(x):   # CPU で float64(MPS は float64 を持てない)
        m = np.zeros(x.shape[1]); q = np.zeros(x.shape[1])
        for j in range(0, len(x), 65536):
            c = np.asarray(x[j:j + 65536], np.float64); m += c.sum(0); q += (c * c).sum(0)
        m /= len(x)
        return m, np.sqrt(np.clip(q / len(x) - m * m, 0, None)) + 1e-6
    cnt = np.bincount(D["ti"], minlength=len(D["text"])).astype(np.float64); T64 = np.asarray(D["text"], np.float64)
    mt = cnt @ T64 / N; st_ = np.sqrt(np.clip(cnt @ (T64 * T64) / N - mt * mt, 0, None)) + 1e-6
    blocks = [np_stats(D["ff"]), np_stats(D["fw"])] + ([] if attn else [(mt, st_)]) + [np_stats(D["s"])]
    mu = torch.as_tensor(np.concatenate([b[0] for b in blocks]), dtype=torch.float32, device=dev)
    sd = torch.as_tensor(np.concatenate([b[1] for b in blocks]), dtype=torch.float32, device=dev); d_in = len(mu)
    def to_dev(x):   # 塊ごとに機器へ(memmap を丸ごと RAM に写さない)
        o = torch.empty(x.shape, dtype=torch.float16, device=dev)
        for j in range(0, len(x), 65536):
            o[j:j + 65536] = torch.from_numpy(np.array(x[j:j + 65536], np.float16)).to(dev)
        return o
    ff = to_dev(D["ff"]); fw = to_dev(D["fw"])
    tx = torch.as_tensor(D["text"]).float().to(dev); ti = torch.as_tensor(D["ti"]).long().to(dev)
    s8 = torch.as_tensor(D["s"]).float().to(dev); Yt = torch.as_tensor(D["a"].reshape(len(D["a"]), -1)).float().to(dev)

    dimg = ff.shape[1] + fw.shape[1]
    if attn:
        pool = make_pool(TT.shape[2], a.n_q).to(dev); d_in = dimg + TT.shape[2] * (a.n_q + 1) + s8.shape[1]

    def X(idx):
        if not attn:
            return (torch.cat([ff[idx].float(), fw[idx].float(), tx[ti[idx]], s8[idx]], 1) - mu) / sd
        xi = (torch.cat([ff[idx].float(), fw[idx].float(), s8[idx]], 1) - mu) / sd
        u, inv = torch.unique(ti[idx], return_inverse=True)
        return torch.cat([xi[:, :dimg], pool(TT[u], MM[u])[inv], xi[:, dimg:]], 1)
    eps = np.unique(D["ep"]); rng = np.random.default_rng(0)
    val_eps = set(rng.choice(eps, max(1, len(eps) // 20), replace=False).tolist())
    va = np.isin(D["ep"], list(val_eps))
    tr_i = torch.as_tensor(np.where(~va)[0]).to(dev); va_i = torch.as_tensor(np.where(va)[0]).to(dev)
    if a.goal:   # ★ 11/03 目標の位置(手先からの向き 3 + 有無 1)を状態の前に挿む。単位は 10cm
        G = np.load(out / (a.feats + ".goals.npy")); has = ~np.isnan(G[:, 0])
        Gt = torch.as_tensor(np.nan_to_num(G)).float().to(dev); Ht = torch.as_tensor(has).float().to(dev)
        d_in += 4
        print(f"目標の位置: 有り {int(has.sum())} / {len(has)} 行・雑音 σ {a.goal_noise}m", flush=True)
    if a.goal_px:   # ★ 11/04 A: Qwen(4B + LoRA)が最初の画面で当てた掴む・置く位置(手本ごと 5 次元、vlm_label.py)
        GP = np.load(out / (a.feats + ".goalpx.npy")); nan = np.isnan(GP[:, 0]); print(f"画面上の目標: 手本 {len(GP)}・答えなし {int(nan.sum())}", flush=True)
        GPt = torch.as_tensor(np.nan_to_num(GP) * 2 - 1).float().to(dev); GPt[:, 4] = torch.as_tensor(np.nan_to_num(GP[:, 4])).float().to(dev)
        ept = torch.as_tensor(D["ep"]).long().to(dev); d_in += 5
    X00 = X

    def X0(idx, train=False):
        x = X00(idx)
        if a.goal_px:
            return torch.cat([x[:, :-8], GPt[ept[idx]], x[:, -8:]], 1)
        if not a.goal:
            return x
        v = Gt[idx] - s8[idx, :3]
        if train and a.goal_noise > 0:
            v = v + a.goal_noise * torch.randn_like(v)
        g4 = torch.cat([v / 0.1 * Ht[idx, None], Ht[idx, None]], 1)
        return torch.cat([x[:, :-8], g4, x[:, -8:]], 1)
    smask = state_mask(d_in, a.state_keep, dev)
    txt_rng = (ff.shape[1] + fw.shape[1], ff.shape[1] + fw.shape[1] + tx.shape[1])
    if a.text_off:   # ★ 11/04 指示文を見せない手: Qwen の位置に頼るしかない形。列は標準化後に 0(= 平均)
        smask[txt_rng[0]:txt_rng[1]] = 0
    def X(idx, train=False):
        x = X0(idx, train) * smask
        if train and a.feat_noise > 0:   # 標準化後の入力に雑音(状態の隠した列には足さない)
            x = x + a.feat_noise * torch.randn_like(x) * smask
        return x
    net = make_head(d_in, a.hidden).to(dev)
    params = list(net.parameters()) + (list(pool.parameters()) if attn else [])
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=1e-4)
    steps = a.epochs * (len(tr_i) // a.batch + 1)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=steps, pct_start=0.05)
    print(f"学習 {len(tr_i)} / 検証 {len(va_i)} フレーム・入力 {d_in} 次元・{steps} step", flush=True)
    for ep in range(a.epochs):
        net.train(); attn and pool.train()
        perm = tr_i[torch.randperm(len(tr_i)).to(dev)]
        for j in range(0, len(perm), a.batch):
            idx = perm[j:j + a.batch]
            loss = (net(X(idx, True)) - Yt[idx]).abs().mean()
            opt.zero_grad(); loss.backward(); opt.step(); sch.step()
        net.eval(); attn and pool.eval()
        with torch.no_grad():
            vl = torch.cat([(net(X(va_i[j:j + 8192])) - Yt[va_i[j:j + 8192]]).abs().mean(1) for j in range(0, len(va_i), 8192)]).mean().item()
        print(f"  epoch {ep + 1}: 学習 L1 {loss.item():.4f}・検証 L1 {vl:.4f}", flush=True)
    sv = {"net": net.state_dict(), "mu": mu.cpu().numpy(), "sd": sd.cpu().numpy(), "d_in": d_in, "qwen": a.qwen, "qwen_layer": a.qwen_layer,
          "text_pool": a.text_pool, "img_size": int(D.get("img_size", 224)), "img_feat": D.get("img_feat", "clsmean"), "feats": a.feats, "state_keep": a.state_keep, "hidden": a.hidden, "goal": a.goal, "goal_px": a.goal_px, "text_off": txt_rng if a.text_off else None}
    if attn:
        sv.update({"pool": pool.state_dict(), "n_q": a.n_q, "tmu": tmu.astype(np.float32), "tsd": tsd.astype(np.float32), "dimg": dimg})
    torch.save(sv, out / a.head)
    print("TRAIN_DONE", flush=True)


def cmd_serve(a):
    import msgpack
    import torch
    import uvicorn
    from fastapi import FastAPI, Request, Response
    out = Path(a.out)
    dev = pick_dev()
    H = torch.load(out / a.head, weights_only=False, map_location="cpu")
    net = make_head(H["d_in"], H.get("hidden", 1024)).to(dev); net.load_state_dict(H["net"]); net.eval()
    smask = state_mask(H["d_in"], H.get("state_keep", "all"), dev)
    if H.get("text_off"):
        smask[H["text_off"][0]:H["text_off"][1]] = 0
    mu = torch.as_tensor(H["mu"]).to(dev); sd = torch.as_tensor(H["sd"]).to(dev)
    enc = Enc(dev, qwen=H.get("qwen", QWEN), layer=H.get("qwen_layer", QWEN_LAYER), img_size=int(H.get("img_size", 224)), img_feat=H.get("img_feat", "clsmean"))
    print(f"画像 {enc.img_size}px・{enc.img_feat}・文 {H.get('qwen', QWEN)} 層 {H.get('qwen_layer', QWEN_LAYER)}・まとめ方 {H.get('text_pool', 'mean')}", flush=True)
    if a.w_text != 1.0 or a.w_goal != 1.0:   # ★ 11/04 重みの直接編集(Weight-Space Programming の型): 1 層目の指示文の列・目標の列を倍率で
        with torch.no_grad():
            W = net[0].weight
            d_tx = enc.text("x").shape[0]; d_img = H["d_in"] - d_tx - 8 - (4 if H.get("goal") else 0)
            W[:, d_img:d_img + d_tx] *= a.w_text
            if H.get("goal"):
                W[:, d_img + d_tx:d_img + d_tx + 4] *= a.w_goal
        print(f"重みの編集: 指示文の列 ×{a.w_text}・目標の列 ×{a.w_goal}(画像 {d_img}・文 {d_tx} 次元)", flush=True)
    attn = H.get("text_pool", "mean") == "attn"
    if attn:
        pool = make_pool(len(H["tmu"]), H["n_q"]).to(dev); pool.load_state_dict(H["pool"]); pool.eval()
        tmu = torch.as_tensor(H["tmu"]).to(dev); tsd = torch.as_tensor(H["tsd"]).to(dev); dimg = H["dimg"]
    fix = json.load(open(a.instr_fix)) if a.instr_fix and Path(a.instr_fix).exists() else {}
    st = {"text": None, "q": [], "hist": [], "oracle": None, "ins": "", "gp": None}
    vlm = None
    if H.get("goal_px"):
        from peft import PeftModel
        from PIL import Image as _Im
        from transformers import AutoModelForImageTextToText, AutoProcessor
        vp = AutoProcessor.from_pretrained(a.vlm_model); vp.tokenizer.padding_side = "left"
        vm = PeftModel.from_pretrained(AutoModelForImageTextToText.from_pretrained(a.vlm_model, dtype=torch.bfloat16).to(dev), a.vlm_adapter).merge_and_unload().eval()

        def vlm(im, ins):   # vlm_label.py と同じ問い・同じ画像 → 5 次元(-1〜1、最後は有無)
            import re
            q = (f"The robot must do this task: \"{ins}\". Where must the robot grasp first, and where must it place that object? "
                 "Answer only JSON: {\"object\": <name>, \"pick\": [x, y], \"place\": [x, y] or null}.")
            t = vp.apply_chat_template([{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": q}]}], add_generation_prompt=True, enable_thinking=False)
            x = vp(text=[t], images=[_Im.fromarray(np.ascontiguousarray(im[::-1, ::-1])).resize((448, 448))], return_tensors="pt").to(dev); x["pixel_values"] = x["pixel_values"].to(torch.bfloat16)
            with torch.no_grad():
                ans = vp.batch_decode(vm.generate(**x, max_new_tokens=60, do_sample=False)[:, x["input_ids"].shape[1]:], skip_special_tokens=True)[0]
            def pt(key):
                g = re.search(rf'"{key}"\s*:\s*\[\s*(-?[\d.]+)\s*,\s*(-?[\d.]+)\s*\]', ans)
                return [float(g.group(1)) / 1000, float(g.group(2)) / 1000] if g else None
            p, pl = pt("pick"), pt("place")
            print("Qwen:", ins[:60], ans[:90].replace(chr(10), " "), flush=True)
            v = np.array((p or [0, 0]) + (pl or [0, 0]), np.float32) * 2 - 1
            return np.concatenate([v, [1.0 if pl else 0.0]]).astype(np.float32)
    app = FastAPI()

    def obs_of(body):
        raw = msgpack.unpackb(body, raw=False)
        o = {}
        for k, v in raw.items():
            if isinstance(v, dict) and "data" in v:
                o[k] = np.frombuffer(v["data"], dtype=np.dtype(v["dtype"])).reshape(v["shape"]).copy()
            else:
                o[k] = np.asarray(v)
        return o

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.post("/reset")
    async def reset(request: Request):
        body = await request.body()
        ins = json.loads(body).get("instruction", "") if body else ""
        ins = fix.get(ins, ins)
        if attn:
            T = (torch.as_tensor(enc.text_tokens(ins)).to(dev) - tmu) / tsd
            with torch.no_grad():
                st["text"] = pool(T[None], torch.ones(1, len(T), dtype=torch.bool, device=dev))[0]
        else:
            st["text"] = enc.text(ins)
        st["q"] = []; st["hist"] = []; st["oracle"] = None; st["ins"] = ins; st["gp"] = None
        return {"status": "ok"}

    @app.post("/oracle")   # ★ 11/03 上限の試し: 測定側が毎手、目標の位置(本当の値)を渡す。採点では呼ばれない
    async def oracle(request: Request):
        st["oracle"] = np.asarray(json.loads(await request.body()), np.float32).reshape(3)
        return {"status": "ok"}

    @app.post("/act")
    async def act(request: Request):
        o = obs_of(await request.body())
        if not st["q"] or a.exec_n == 0 or len(st["q"]) <= CHUNK - a.exec_n:
            f = np.asarray(o["agentview_image"], np.uint8)[None]
            w = np.asarray(o["robot0_eye_in_hand_image"], np.uint8)[None]
            s9 = np.concatenate([np.asarray(o["robot0_eef_pos"], np.float32).reshape(3), np.asarray(o["robot0_eef_quat"], np.float32).reshape(4),
                                 np.asarray(o["robot0_gripper_qpos"], np.float32).reshape(2)])
            with torch.no_grad():
                if attn:
                    xi = (torch.as_tensor(np.concatenate([enc.img(f)[0], enc.img(w)[0], state8(s9)]).astype(np.float32)).to(dev) - mu) / sd
                    xx = torch.cat([xi[:dimg], st["text"], xi[dimg:]])
                else:
                    x = np.concatenate([enc.img(f)[0], enc.img(w)[0], st["text"], state8(s9)]).astype(np.float32)
                    xx = (torch.as_tensor(x).to(dev) - mu) / sd
                if H.get("goal_px"):
                    if st["gp"] is None:
                        st["gp"] = torch.as_tensor(vlm(f[0], st["ins"])).to(dev)
                    xx = torch.cat([xx[:-8], st["gp"], xx[-8:]])
                if H.get("goal"):   # 目標の位置(上限の試しでは測定側が oracle_target を送る。無ければ「無し」)
                    if st["oracle"] is not None:
                        v = (st["oracle"] - s9[:3]) / 0.1
                        g4 = torch.as_tensor(np.concatenate([v, [1.0]]).astype(np.float32)).to(dev)
                    else:
                        g4 = torch.zeros(4, device=dev)
                    xx = torch.cat([xx[:-8], g4, xx[-8:]])
                y = net(xx * smask).view(CHUNK, 7).cpu().numpy()
            if a.exec_n == 0:   # ★ 11/03 毎手で推論し、過去の塊の同じ時刻の予測を指数の重みで平均(新しいほど重い)
                st["hist"] = [(h, k + 1) for h, k in st["hist"] if k + 1 < CHUNK] + [(y, 0)]
                w = np.array([math.exp(-a.ens_m * k) for _, k in st["hist"]])
                y0 = sum(wi * h[k] for wi, (h, k) in zip(w, st["hist"])) / w.sum()
                y = np.concatenate([y0[None], y[1:]])
            y[:, :6] = np.clip(y[:, :6], -1, 1); y[:, 6] = np.where(y[:, 6] > 0, 1.0, -1.0)
            st["q"] = list(y)
        a_ = st["q"].pop(0)
        return Response(content=msgpack.packb({"data": np.asarray(a_, np.float32).tobytes()}, use_bin_type=True), media_type="application/x-msgpack")

    print(f"t3lite サーバ ポート {a.port}", flush=True)
    uvicorn.run(app, host="0.0.0.0", port=a.port, log_level="warning")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["feats", "goals", "train", "serve"])
    ap.add_argument("--out", default="/work/t3lite")
    ap.add_argument("--mix", default="/work/mix_r3_r3t3m2")
    ap.add_argument("--groups", default="t3grid,t3r2,t3lang")
    ap.add_argument("--stride", type=int, default=3)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--instr-fix", default="/work/kit/work/evalcfg/r3_instr_fix.json")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch", type=int, default=2048)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--port", type=int, default=8670)
    ap.add_argument("--qwen", default=QWEN, help="文のモデル(例 Qwen/Qwen3.5-0.8B)")
    ap.add_argument("--qwen-layer", type=int, default=QWEN_LAYER)
    ap.add_argument("--head", default="head.pt", help="学習の出力・サーバの読み込み(文のモデルを変えて並べる用)")
    ap.add_argument("--text-pool", choices=["mean", "attn"], default="mean", help="attn = 固定 Qwen のトークンに学ぶ注目(問い --n-q 本)")
    ap.add_argument("--n-q", type=int, default=4)
    ap.add_argument("--state-keep", choices=["all", "grip", "none"], default="all", help="状態のどこを見せるか(grip = グリッパだけ)")
    ap.add_argument("--feat-noise", type=float, default=0.0, help="学習中、標準化後の入力に足す雑音の σ")
    ap.add_argument("--w-text", type=float, default=1.0, help="サーバで 1 層目の指示文の列の重みに掛ける倍率(重みの直接編集)")
    ap.add_argument("--w-goal", type=float, default=1.0, help="サーバで 1 層目の目標の位置の列の重みに掛ける倍率")
    ap.add_argument("--exec-n", type=int, default=CHUNK, help="塊のうち実行する手数(0 = 毎手推論して平均化)")
    ap.add_argument("--ens-m", type=float, default=0.5, help="平均化で古い予測を弱める速さ(新しい予測ほど重い)")
    ap.add_argument("--text-off", action="store_true", help="手に指示文を見せない(Qwen の位置だけ)")
    ap.add_argument("--goal-px", action="store_true", help="Qwen が当てた画面上の掴む・置く位置(<feats>.goalpx.npy)を入力に足す")
    ap.add_argument("--vlm-model", default="Qwen/Qwen3.5-4B"); ap.add_argument("--vlm-adapter", default="/work/t3g/ft_q4b")
    ap.add_argument("--goal", action="store_true", help="目標の位置(<feats>.goals.npy)を入力に足す")
    ap.add_argument("--goal-noise", type=float, default=0.02, help="学習中に目標の位置へ足す雑音 σ(m)")
    ap.add_argument("--hidden", type=int, default=1024)
    ap.add_argument("--img-feat", choices=["clsmean", "grid3"], default="clsmean", help="grid3 = CLS + パッチの 3×3 平均(位置を残す)")
    ap.add_argument("--feats", default="feats.pt", help="特徴のファイル名(版を並べる用)")
    ap.add_argument("--img-size", type=int, default=224, help="DINOv2 に入れる大きさ(14 の倍数)。手本は 128² なので 126 で足りる")
    a = ap.parse_args()
    {"feats": cmd_feats, "goals": cmd_goals, "train": cmd_train, "serve": cmd_serve}[a.cmd](a)
