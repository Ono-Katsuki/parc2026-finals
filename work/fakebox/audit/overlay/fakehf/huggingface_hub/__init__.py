import os, shutil, fnmatch
__version__ = "0.0-fake"
ROOT = "/tmp/fakebox/hf"
def _repo(r): return os.path.join(ROOT, r.replace("/", "__"))
def _fail(op):
    f = os.environ.get("FAKE_HF_FAIL", "")
    if f == "1" or op in f.split(","): raise RuntimeError(f"fake HF failure ({op})")
    with open("/tmp/fakebox/hf.log", "a") as lf: lf.write(f"{op}\n")
class HfApi:
    def __init__(self, token=None, **kw): self.token = token
    def create_repo(self, repo_id, repo_type=None, private=None, exist_ok=False, **kw):
        _fail("create"); os.makedirs(_repo(repo_id), exist_ok=True)
    def upload_folder(self, folder_path, path_in_repo, repo_id, repo_type=None, commit_message=None, **kw):
        _fail("upload")
        if path_in_repo in os.environ.get("FAKE_HF_FAIL_DST", "").split(","): raise RuntimeError(f"fake HF failure for {path_in_repo}")
        if path_in_repo in os.environ.get("FAKE_HF_SLOW_DST", "").split(","):
            import time; open("/tmp/fakebox/hf.log", "a").write(f"slow upload start {path_in_repo}\n"); time.sleep(float(os.environ.get("FAKE_HF_SLEEP") or 5))
        dst = os.path.join(_repo(repo_id), path_in_repo)
        shutil.copytree(folder_path, dst, dirs_exist_ok=True)
        open("/tmp/fakebox/hf.log", "a").write(f"upload_folder {folder_path} -> {path_in_repo}\n")
    def upload_file(self, path_or_fileobj, path_in_repo, repo_id, repo_type=None, commit_message=None, **kw):
        _fail("upload"); dst = os.path.join(_repo(repo_id), path_in_repo); os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copyfile(path_or_fileobj, dst)
        open("/tmp/fakebox/hf.log", "a").write(f"upload_file {path_or_fileobj} -> {path_in_repo}\n")
    def list_repo_files(self, repo_id, repo_type=None, **kw):
        _fail("list"); r = _repo(repo_id); out = []
        for d, _, fs in os.walk(r):
            for f in fs: out.append(os.path.relpath(os.path.join(d, f), r))
        return out
def hf_hub_download(repo_id, filename, repo_type=None, local_dir=None, token=None, revision=None, **kw):
    _fail("download"); src = os.path.join(_repo(repo_id), filename)
    if not os.path.isfile(src): raise FileNotFoundError(f"fake HF: {repo_id}:{filename}")
    dst = os.path.join(local_dir, filename); os.makedirs(os.path.dirname(dst), exist_ok=True); shutil.copyfile(src, dst); return dst
def snapshot_download(repo_id, repo_type=None, revision=None, token=None, allow_patterns=None, local_dir=None, max_workers=None, **kw):
    _fail("download"); r = _repo(repo_id)
    if not os.path.isdir(r): raise FileNotFoundError(f"fake HF: repo {repo_id}")
    pats = [allow_patterns] if isinstance(allow_patterns, str) else allow_patterns
    for d, _, fs in os.walk(r):
        for f in fs:
            rel = os.path.relpath(os.path.join(d, f), r)
            if pats and not any(fnmatch.fnmatch(rel, p) for p in pats): continue
            dst = os.path.join(local_dir, rel); os.makedirs(os.path.dirname(dst), exist_ok=True); shutil.copyfile(os.path.join(d, f), dst)
    return local_dir
