#!/usr/bin/env python3
"""对已有 transcript.json 做 retroactive 质量过滤，无需重新转录"""
import json, re, glob, hashlib
from pathlib import Path
from collections import Counter

TDIR = Path("/Users/xlzj/Downloads/Lnai/transcripts")

# BGM 特征词（视频固定文字被误识别）
BGM_ARTIFACTS = [
    "明镜与点点栏目", "字幕", "YK", "请不吝点赞", "订阅", "转发", "打赏",
    "YoYo", "Theater", "Series", "Exclusive", "优优独播",
]

def is_bgm_artifact(text):
    """检测是否BGM固定文字误识别"""
    for artifact in BGM_ARTIFACTS:
        if artifact.lower() in text.lower():
            return True
    return False

def quality_filter(segments):
    """对 segment 列表做质量过滤，返回 (保留, 丢弃)"""
    kept = []
    dropped = 0
    last_texts = []

    for seg in segments:
        txt = seg.get("text", "").strip()

        # 第二层: 文本规则
        if not txt or len(txt) < 2:
            dropped += 1; continue

        # 纯英文短文本
        ascii_count = sum(1 for c in txt if ord(c) < 128)
        if ascii_count / max(len(txt), 1) > 0.8 and len(txt) < 15:
            dropped += 1; continue

        # 中文占比
        cn_chars = len(re.findall(r'[\u4e00-\u9fff]', txt))
        if cn_chars / max(len(txt), 1) < 0.25 and len(txt) < 15:
            dropped += 1; continue

        # 单字复读
        if len(set(txt.replace(" ", ""))) <= 2 and len(txt) > 5:
            dropped += 1; continue

        if cn_chars < 2:
            dropped += 1; continue

        # BGM 特征词
        if is_bgm_artifact(txt):
            dropped += 1; continue

        # 第三层: 连续重复
        last_texts.append(txt)
        if len(last_texts) > 5:
            last_texts.pop(0)
        if len(last_texts) >= 3 and len(set(last_texts[-3:])) == 1:
            dropped += 1; continue

        kept.append(seg)

    return kept, dropped

# 逐个处理
total_kept = 0
total_dropped = 0
n_files = 0

for f in sorted(TDIR.glob("*_transcript.json")):
    with open(f) as fp:
        segs = json.load(fp)

    kept, dropped = quality_filter(segs)
    n_files += 1
    total_kept += len(kept)
    total_dropped += dropped

    # 覆盖原文件
    with open(f, "w") as fp:
        json.dump(kept, fp, ensure_ascii=False, indent=2)

    if dropped > 0:
        print(f"  {f.stem[:40]}: {len(segs)} → {len(kept)} (丢弃{dropped})")

print(f"\n总计: {n_files} 文件, {total_kept+total_dropped} → {total_kept} ({total_dropped}丢弃)")
print(f"过滤率: {100*total_dropped/(total_kept+total_dropped):.1f}%")

# 重新生成汇总
print("\n重新生成 _all_transcripts.json...")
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
print("完成!")
