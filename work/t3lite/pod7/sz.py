import numpy as np, glob, json, io
from PIL import Image
p=sorted(glob.glob("/root/sim/pre/work/t3lite/c7y_ho/*.npz"))[0]; z=np.load(p,allow_pickle=True); print(p, z["image"].shape, z["cm"].shape)
for f in sorted(glob.glob("/root/sim/pre/work/t3lite/yawd/*.npz"))[:40]:
    z=np.load(f,allow_pickle=True)
    if "F" in z: print(f.split("/")[-1], len(z["F"]), Image.open(io.BytesIO(np.asarray(z["F"][0],np.uint8).tobytes())).size)
