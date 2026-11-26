"""★ 11/08 near_ref.py の NRef だけ(import 用)。"""
import torch, torch.nn as nn
from refine_dino import Stream
class NRef(nn.Module):
    def __init__(s, d=32, w=64, dc=11, G=32, p=.1):
        super().__init__(); s.w = Stream(d, w, dc, G); n = (w // 2) * ((G + 3) // 4) ** 2; s.m = nn.Sequential(nn.Dropout(p), nn.Linear(n + dc, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, 3))
    def forward(s, w, c): return s.m(torch.cat([s.w(w, c), c], 1))
