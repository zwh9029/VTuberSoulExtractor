#!/usr/bin/env python3
"""回溯转换所有 transcript.json 中的繁→简，并更新 _all_transcripts"""
import json, glob, hashlib
from pathlib import Path
from zhconv import convert

TDIR = Path("/Users/xlzj/Downloads/Lnai/transcripts")

total_before = 0
total_after = 0
changed = 0

for f in sorted(TDIR.glob("*_transcript.json")):
    with open(f) as fp:
        segs = json.load(fp)

    mod = False
    for s in segs:
        orig = s.get("text", "")
        conv = convert(orig, "zh-cn")
        if conv != orig:
            s["text"] = conv
            total_before += len(orig)
            total_after += len(conv)
            mod = True

    if mod:
        changed += 1
        with open(f, "w") as fp:
            json.dump(segs, fp, ensure_ascii=False, indent=2)

print(f"已转换 {changed} 个文件")

# 重新生成汇总
all_segs = []
seen = set()
for f in sorted(TDIR.glob("*_transcript.json")):
    with open(f) as fp:
        for seg in json.load(fp):
            h = hashlib.md5(seg["text"].encode()).hexdigest()
            if h not in seen:
                seen.add(h)
                all_segs.append(seg)

summary = {
    "total_segments": len(all_segs),
    "total_chars": sum(len(s["text"]) for s in all_segs),
    "segments": sorted(all_segs, key=lambda x: (x.get("source", ""), x.get("start", 0))),
}
with open(TDIR / "_all_transcripts.json", "w") as f:
    json.dump(summary, f, ensure_ascii=False, indent=2)
with open(TDIR / "_all_transcripts.txt", "w") as f:
    for s in summary["segments"]:
        f.write(f"[{s.get('source','?')} {s.get('start',0):.0f}s] {s['text']}\n")

print(f"汇总: {len(all_segs)} 条, {summary['total_chars']} 字符")
print("完成! _all_transcripts 已是纯简体")
