"""Chạy nguyên văn microgpt.py (1.000 bước, hạt giống 42) một lần và lưu trọng số vào trong_so.json."""
import json, os, runpy, sys, time
from microgpt_ham import TEP, so

DAY = os.path.dirname(os.path.abspath(__file__))
os.chdir(os.path.dirname(TEP))  # nơi có input.txt
t = time.time()
g = runpy.run_path(TEP)
giay = time.time() - t
json.dump({"uchars": g["uchars"], "n_layer": g["n_layer"], "n_embd": g["n_embd"], "n_head": g["n_head"],
           "block_size": g["block_size"], "loss_cuoi": g["loss"].data, "state_dict": {k: so(w) for k, w in g["state_dict"].items()}},
          open(os.path.join(DAY, "trong_so.json"), "w"))
print(f"\nPython {sys.version.split()[0]}, {len(g['params'])} tham số, {giay:.0f} giây")
