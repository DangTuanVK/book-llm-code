"""Đếm chữ tiếng Việt có dấu trong phần trả lời của dee trước và sau bản vá. Dùng: dem_nhat_ky.py NHẬT_KÝ..."""
import sys, unicodedata
for t in sys.argv[1:]:
    s = open(t, encoding="utf-8", errors="replace").read().split("</think>")[1].split("\n[")[0]
    chan = [c for c in s if c in "ơƠưƯ" or 0x1E80 <= ord(c) <= 0x1EFF]
    giu = [c for c in s if ord(c) > 127 and c.isalpha() and c not in chan]
    tu = [w for w in s.split() if any(c.isalpha() for c in w)]
    print(f"{t.split('/')[-1]}: {len(s)} ký tự, {len(tu)} từ, chữ thuộc nhóm bị chặn {len(chan)}, chữ có dấu khác {len(giu)}, ký tự hỏng {s.count(chr(0xFFFD))}; {''.join(chan[:12])}")
