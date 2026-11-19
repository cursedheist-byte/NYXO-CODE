import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.tokenizer import NyxoTokenizer

tokenizer = NyxoTokenizer.from_pretrained(
    "configs/tokenizer/phase8_byte_level_bpe_32k_v1"
)
path = "studio/workspace/datasets/nyxo-code-multilang-corpus-v1/train.jsonl"

start = time.perf_counter()
records = []
with open(path, encoding="utf-8") as handle:
    for index, line in enumerate(handle):
        records.append(json.loads(line))
        if index >= 49999:
            break
parsed = time.perf_counter()
characters = sum(len(r.get("text", "")) for r in records)
print(f"json parse 50k records: {parsed - start:.1f}s ({characters:,} chars)")

texts = [r.get("text", "") for r in records]
before = time.perf_counter()
encoded = tokenizer.encode_batch(texts)
after = time.perf_counter()
print(f"encode_batch 50k texts: {after - before:.1f}s")

before = time.perf_counter()
encoded2 = [tokenizer.encode(t) for t in texts[:5000]]
after = time.perf_counter()
print(f"single encode 5k texts: {after - before:.1f}s -> {(after - before) * 10:.1f}s for 50k")

scale = 12.2
print(
    f"projected for the full corpus: json {(parsed - start) * scale:.0f}s, "
    f"batch-encode {(after - before) * 2 * scale:.0f}s"
)
