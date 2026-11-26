# Mac で提出サーバをそのまま動かす確認用(提出物には入れない): cuda → mps・bf16 → f16 に置き換えるだけ。policy_server.py は無変更で実行
import runpy, sys, torch
torch.cuda.get_device_name = lambda *_: "Mac MPS(確認用)"
torch.nn.Module.cuda = lambda self, *a, **k: self.to("mps")
_to = torch.Tensor.to
def to(self, *a, **k):
    a = tuple("mps" if x == "cuda" else (torch.float16 if x is torch.bfloat16 else x) for x in a)
    return _to(self, *a, **k)
torch.Tensor.to = to
from transformers import BatchFeature
_bt = BatchFeature.to
BatchFeature.to = lambda self, *a, **k: _bt(self, *tuple("mps" if x == "cuda" else x for x in a), **k)
import transformers
_fp = transformers.AutoModelForImageTextToText.from_pretrained
transformers.AutoModelForImageTextToText.from_pretrained = staticmethod(lambda *a, **k: _fp(*a, **{**k, "dtype": torch.float16}))
sys.argv = ["policy_server.py", "--port", "8741"]
runpy.run_path("policy_server.py", run_name="__main__")
