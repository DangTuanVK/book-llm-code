"""Tạo prompt dài từ README của mô hình (văn bản tiếng Anh). Dùng: prompt_dai.py SỐ_KÝ_TỰ"""
import os, sys
p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../code-llm/dynamic-engram-engine/POSTMORTEM.md")
print("Summarize this text.\n\n" + open(p, encoding="utf8").read().encode("ascii", "ignore").decode()[: int(sys.argv[1])])
