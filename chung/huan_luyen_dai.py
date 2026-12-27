"""Như huan_luyen.py nhưng đổi số bước huấn luyện: python3.11 huan_luyen_dai.py 10000. Ghi trong_so_<số bước>.json."""
import json, os, sys, time
from microgpt_ham import TEP, so

DAY = os.path.dirname(os.path.abspath(__file__)); n = int(sys.argv[1])
s = open(TEP, encoding="utf8").read(); a = "num_steps = 1000 "; assert s.count(a) == 1
os.chdir(os.path.dirname(TEP)); g = {"__name__": "x"}; t = time.time()
exec(compile(s.replace(a, f"num_steps = {n} "), TEP, "exec"), g)
json.dump({"uchars": g["uchars"], "n_layer": g["n_layer"], "n_embd": g["n_embd"], "n_head": g["n_head"], "block_size": g["block_size"],
           "state_dict": {k: so(w) for k, w in g["state_dict"].items()}}, open(os.path.join(DAY, f"trong_so_{n}.json"), "w"))
print(f"\n{n} bước, {time.time() - t:.0f} giây")
