#!/bin/bash
# Kiểm mã trích, dựng sách, báo lỗi và ghép ảnh các trang của một chương để xem bố cục.
# Dùng: dung_chuong.sh SỐ_CHƯƠNG [THƯ_MỤC_ẢNH]   (cần pdftotext, pdftoppm; môi trường micromamba "img" có Pillow)
N=$1; [[ $N =~ ^[0-9]+$ ]] || { echo "Dùng: $0 SỐ_CHƯƠNG [THƯ_MỤC_ẢNH]"; exit 2; }
A=${2:-$(mktemp -d)}; mkdir -p "$A"; A=$(cd "$A" && pwd); cd "$(dirname "$0")/../.." || exit 2; R=0
python3.11 code/phuluc/kiemnguon.py || R=1
timeout 300 ./build.sh > "$A/dung.txt" 2>&1 < /dev/null; K=$?; echo "build.sh: mã thoát $K"; [ $K = 0 ] || R=1
grep -nE '^! |^l\.[0-9]+' -A2 "$A/dung.txt" | head -12
grep -nE 'undefined|Missing character|too large' main.log | grep -v TimesNew | head
awk -v a="chapters/ch$N/main.tex" -v b="chapters/ch$((N+1))/main.tex" 'index($0,a){f=1} index($0,b){f=0} f&&/Overfull/' main.log
read -r D C < <(pdftotext -layout main.pdf - | python3.11 -c "
import re, sys
t = sys.stdin.read().split('\f'); n = int(sys.argv[1])
tim = lambda k: next((i + 1 for i, p in enumerate(t) if re.search(rf'^\s*Chương {k}\s*$', p, re.M) and 'Nội dung chương' in p), 0)
d, c = tim(n), tim(n + 1); print(d, c - 1 if c else min(len(t) - 1, d + 59) if d else 0)" "$N")
[ "${D:-0}" -gt 0 ] || { echo "không tìm thấy chương $N trong main.pdf"; exit 1; }
echo "chương $N: trang PDF $D đến $C (có thể gồm trang bìa của phần sau)"
rm -f "$A"/trang-*.png "$A"/ghep-*.png; pdftoppm -r 60 -f "$D" -l "$C" -png main.pdf "$A/trang"
micromamba run -n img python3 - "$A" <<'P' || R=1
import glob, sys
from PIL import Image
A = sys.argv[1]; f = sorted(glob.glob(A + "/trang-*.png"))
for n in range(0, len(f), 8):
    im = [Image.open(x) for x in f[n:n + 8]]; w, h = im[0].size; o = Image.new("RGB", (4 * w, 2 * h), "white")
    for i, x in enumerate(im): o.paste(x, (i % 4 * w, i // 4 * h))
    o.save(f"{A}/ghep-{n // 8}.png"); print(f"{A}/ghep-{n // 8}.png")
P
exit $R
