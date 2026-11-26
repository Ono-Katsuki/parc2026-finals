import subprocess, tarfile, sys, os, json
FID = sys.argv[1]; LIMIT = int(sys.argv[2]) if len(sys.argv) > 2 else 400
URL = f"https://drive.usercontent.google.com/download?id={FID}&export=download&confirm=t"
def rng(a, b):
    return subprocess.run(["curl", "-sL", "-r", f"{a}-{b}", URL], capture_output=True, check=True).stdout
off = 0; n = 0; out = []
while n < LIMIT:
    h = rng(off, off + 511)
    if len(h) < 512 or h == b"\0" * 512:
        print("END at", off); break
    ti = tarfile.TarInfo.frombuf(h, "utf-8", "surrogateescape")
    out.append((off, ti.name, ti.size)); n += 1
    if "/meta/" in ti.name and ti.isfile() and ti.size < 20_000_000:
        data = rng(off + 512, off + 512 + ti.size - 1)
        p = os.path.join("/tmp/l90meta", ti.name.replace("/", "__"))
        open(p, "wb").write(data)
        print("取得", ti.name, ti.size, flush=True)
    off += 512 + ((ti.size + 511) // 512) * 512
json.dump(out, open("/tmp/l90meta/_index.json", "w"))
print("members", n)
for o, nm, s in out[:6] + out[-6:]: print(o, nm, s)
