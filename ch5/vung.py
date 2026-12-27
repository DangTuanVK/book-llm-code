"""In vị trí trong tệp GGUF của các lát ứng với trọng số gốc đã tải: tên, byte đầu, byte cuối, kiểu, số cột, số hàng."""
import math, os, sys
sys.dont_write_bytecode = True; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "ch4"))
from bpe import doc_gguf
KHOI = {8: (32, 34), 12: (256, 144), 13: (256, 176), 14: (256, 210), 23: (256, 136)}
_, ts, goc = doc_gguf(sys.argv[1]); d = {t[0]: t for t in ts}
def lat(ten, tensor, hang):
    _, c, k, o = d[tensor]; b = c[0] // KHOI[k][0] * KHOI[k][1]
    print(ten, goc + o, goc + o + b * hang, k, c[0], hang)
for l in (0, 16, 36):
    for k, h in (("gate", 512), ("up", 512), ("down", 2048)): lat(f"L{l}.{k}", f"blk.{l}.ffn_{k}_exps.weight", 16 * h)
lat("L3.q", "blk.3.attn_q.weight", 8192); lat("L3.o", "blk.3.attn_output.weight", 2048); lat("L0.out", "blk.0.ssm_out.weight", 2048); lat("lm_head", "output.weight", 16384)
