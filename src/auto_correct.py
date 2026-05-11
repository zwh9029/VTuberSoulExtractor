#!/usr/bin/env python3
"""自动化 LLM 纠错：批量发给 DeepSeek API，合并为 corrected_dialogues.jsonl

用法:
  python auto_correct.py --api-key sk-xxx
  python auto_correct.py --api-key sk-xxx --start 1 --end 10   # 只跑前10批测试
"""
import os, sys, json, time, argparse, glob
from collections import Counter
from openai import OpenAI

OUTPUT_DIR = "/Users/xlzj/Downloads/Lnai/output"

def main():
    parser = argparse.ArgumentParser(description="DeepSeek V4 Pro 批量纠错")
    parser.add_argument("--api-key", required=True)
    parser.add_argument("--base-url", default="https://api.deepseek.com")
    parser.add_argument("--model", default="deepseek-v4-pro")
    parser.add_argument("--start", type=int, default=1)
    parser.add_argument("--end", type=int, default=9999)
    args = parser.parse_args()

    client = OpenAI(api_key=args.api_key, base_url=args.base_url)

    batches = sorted(glob.glob(f"{OUTPUT_DIR}/correct_batch_*_prompt.txt"))
    if not batches:
        print("无批次文件，请先运行: python pipeline.py correct"); return

    end_idx = min(args.end, len(batches))
    print(f"共 {len(batches)} 批次, 处理 {args.start}-{end_idx}")
    print(f"API: {args.base_url} / {args.model}\n")

    all_objects = []
    for idx in range(args.start - 1, end_idx):
        batch_file = batches[idx]
        i = idx + 1

        with open(batch_file) as f: prompt = f.read()

        try:
            resp = client.chat.completions.create(
                model=args.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.1,
                max_tokens=4096,
            )
            content = resp.choices[0].message.content or ""
        except Exception as e:
            print(f"[{i}/{len(batches)}] ❌ {e}")
            time.sleep(2)
            continue

        # 提取 JSONL 行
        count = 0
        for line in content.split("\n"):
            line = line.strip()
            if line.startswith("{") and line.endswith("}"):
                try:
                    obj = json.loads(line)
                    all_objects.append(obj)
                    count += 1
                except json.JSONDecodeError:
                    pass

        pct = 100 * (i - args.start + 1) / (end_idx - args.start + 1)
        bar = "█" * int(20 * (i - args.start + 1) / (end_idx - args.start + 1)) + "░" * (20 - int(20 * (i - args.start + 1) / (end_idx - args.start + 1)))
        print(f"  [{pct:3.0f}%] {bar} 批次{i}/{len(batches)} ✅ {count}条 (累计{len(all_objects)})")
        time.sleep(0.3)

    # 去重 + 保存
    seen = set()
    unique = []
    for obj in all_objects:
        key = obj.get("原始", "") + obj.get("纠错", "")
        if key not in seen:
            seen.add(key)
            unique.append(obj)

    out = f"{OUTPUT_DIR}/corrected_dialogues.jsonl"
    with open(out, "w") as f:
        for obj in unique: f.write(json.dumps(obj, ensure_ascii=False) + "\n")

    # 统计
    fixed = sum(1 for o in unique if o.get("纠错") != o.get("原始"))
    non_host = sum(1 for o in unique if o.get("非主播"))
    quirks = []
    for o in unique:
        for q in o.get("口癖标记", []): quirks.append(q)

    print(f"\n{'='*60}")
    print(f"✅ 完成! → {out}")
    print(f"   总行: {len(unique)}  |  纠错: {fixed}  |  非主播: {non_host}")
    if quirks:
        # 口癖标记可能是字符串或字典，统一处理
        flat = []
        for q in quirks:
            if isinstance(q, dict):
                for k, v in q.items(): flat.append(f"{k}→{v}")
            elif isinstance(q, list):
                flat.extend(str(x) for x in q)
            else:
                flat.append(str(q))
        print(f"   口癖映射: {Counter(flat).most_common(15)}")
    print(f"{'='*60}")

if __name__ == "__main__":
    main()
