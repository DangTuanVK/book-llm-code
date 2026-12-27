#!/bin/bash
# Lần theo encode_piece của dee bằng gdb: dừng sau mỗi lần ghép. Dùng: lan_theo.sh TỆP.gguf "văn bản"
cd "$(dirname "$0")"; T=$(mktemp -d); DEE=../../code-llm/dynamic-engram-engine
g++ -std=c++20 -O0 -g -I$DEE/src -o $T/ma ma_dee.cpp; echo "$2" > $T/vao
N=$(grep -n 'syms.erase(syms.begin' $DEE/src/qwen25_gguf_tokenizer.hpp | cut -d: -f1)
cat > $T/lenh <<G
break qwen25_gguf_tokenizer.hpp:$N
commands
silent
printf "ghep tai %d, hang %d, truoc khi ghep co %d ky hieu, token moi %d\n", (int)best_idx, best_rank, (int)(syms._M_impl._M_finish - syms._M_impl._M_start), syms._M_impl._M_start[best_idx]
continue
end
run $1 < $T/vao
G
gdb -batch -x $T/lenh $T/ma > $T/ra 2>&1; grep -aE '^ghep|^[0-9 ]+$' $T/ra || tail -5 $T/ra; rm -r $T
