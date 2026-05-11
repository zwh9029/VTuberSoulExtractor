#!/usr/bin/env python3
"""
Lnai Pipeline v4 — 虚拟主播人格提取
====================================
每阶段独立进程并行，MLX进程隔离，安全稳定。

用法:
  /usr/bin/python3 pipeline.py separate      # 阶段2: 并行分离 (ProcessPool)
  /usr/bin/python3 pipeline.py transcribe    # 阶段3: 并行转录 (ProcessPool)
  /usr/bin/python3 pipeline.py dialogue      # 阶段4: 分析
  /usr/bin/python3 pipeline.py personality   # 阶段5: 人格
  /usr/bin/python3 pipeline.py all           # 一键 2→5
"""
import os, sys, json, time, glob, re, hashlib, subprocess, argparse
from pathlib import Path
from datetime import datetime
from collections import Counter
import warnings; warnings.filterwarnings("ignore")
import numpy as np

BASE = Path("/Users/xlzj/Downloads/Lnai")
VDIR = BASE / "videos"; SDIR = BASE / "speech_slices"
TDIR = BASE / "transcripts"; ODIR = BASE / "output"; LDIR = BASE / "logs"
FFMPEG = "/Users/xlzj/Library/Python/3.9/bin/ffmpeg"
for d in [VDIR, SDIR, TDIR, ODIR, LDIR]: d.mkdir(parents=True, exist_ok=True)

def ff(args): subprocess.run([FFMPEG,"-y","-loglevel","error"]+args, capture_output=True)
def adur(p):
    r=subprocess.run([FFMPEG,"-i",str(p)],capture_output=True,text=True)
    for l in (r.stdout+r.stderr).split("\n"):
        if "Duration" in l:
            x=l.split("Duration: ")[1].split(",")[0].split(":"); return float(x[0])*3600+float(x[1])*60+float(x[2])
    return 0
def ft(s):
    if s<60: return f"{s:.0f}s"
    if s<3600: return f"{s/60:.0f}m"
    return f"{s/3600:.1f}h"

# ===== 阶段2: 并行 Speech/Music 分离 =====
def _sep_one(m4a_path):
    """子进程：处理单个音频文件"""
    name=m4a_path.stem; sc=TDIR/f"{name}_segments.json"; sd=SDIR/name
    if sc.exists() and sd.exists() and list(sd.glob("*.opus")):
        with open(sc) as f: d=json.load(f); return (True,name,d["total_speech_sec"],d["total_sec"],"cached")
    wav=LDIR/f"_sep_{name}.wav"
    if not wav.exists(): ff(["-i",str(m4a_path),"-ac","1","-ar","16000",str(wav)])
    dur=adur(wav)
    if dur==0: wav.unlink(missing_ok=True); return (False,name,0,0,"dur=0")
    try:
        from inaSpeechSegmenter import Segmenter
        seg=Segmenter(vad_engine='sm',detect_gender=False); result=seg(str(wav))
    except Exception as e: wav.unlink(missing_ok=True); return (False,name,0,0,str(e)[:60])
    sr,cur=[],None
    for lbl,s,e in result:
        if lbl=='speech':
            if cur is None: cur=[s,e]
            elif s-cur[1]<=3: cur[1]=e
            else:
                if cur[1]-cur[0]>=2: sr.append((round(cur[0],1),round(cur[1],1)))
                cur=[s,e]
    if cur and cur[1]-cur[0]>=2: sr.append((round(cur[0],1),round(cur[1],1)))
    sp=sum(e-s for s,e in sr); lbs={}
    for lbl,s,e in result: lbs[lbl]=lbs.get(lbl,0)+e-s
    with open(sc,"w") as f: json.dump({"speech_ranges":sr,"label_stats":lbs,"total_sec":dur,"total_speech_sec":sp},f)
    sd.mkdir(parents=True,exist_ok=True)
    for i,(s,e) in enumerate(sr):
        p=sd/f"seg{i:04d}_{int(s)}_{int(e)}.opus"
        if not p.exists(): ff(["-threads","0","-i",str(wav),"-ss",str(s),"-t",str(e-s),"-c:a","libopus","-b:a","32k",str(p)])
    wav.unlink(missing_ok=True)
    return (True,name,sp,dur,None)

def stage2():
    print("\n"+"="*60); print(" 阶段 2/5: 并行分离 ".center(56,"─")); print("="*60)
    files=sorted(VDIR.glob("*.m4a"))
    if not files: print("无文件"); return
    nt=len(files); nc=sum(1 for p in files if (TDIR/f"{p.stem}_segments.json").exists() and (SDIR/p.stem).exists() and list((SDIR/p.stem).glob("*.opus")))
    import multiprocessing; nw=min(multiprocessing.cpu_count()//2,6)
    print(f"\n文件:{nt} | 已缓存:{nc} | 并行:{nw} workers\n")
    from concurrent.futures import ProcessPoolExecutor, as_completed
    tsec=ts=nd=0; failed=[]; t0=time.time()
    with ProcessPoolExecutor(max_workers=nw) as pool:
        futs={pool.submit(_sep_one,p):p for p in files}
        for fu in as_completed(futs):
            nd+=1; pct=100*nd/nt; bar="█"*int(20*nd/nt)+"░"*(20-int(20*nd/nt))
            try: ok,nm,sp,du,err=fu.result()
            except: ok,nm,sp,du,err=False,futs[fu].stem,0,0,"crash"
            if ok and err=="cached": tsec+=sp; ts+=du; print(f"  [{pct:3.0f}%] {bar} ✅ 已缓存  {ft(sp):>6s}  {nm[:30]}")
            elif ok: tsec+=sp; ts+=du; eta=ft((time.time()-t0)/max(nd-nc,1)*(nt-nd)); print(f"  [{pct:3.0f}%] {bar} ✅ 语音:{sp/du*100:.0f}%  {ft(sp):>6s}  ETA:{eta}  {nm[:25]}")
            else: print(f"  [{pct:3.0f}%] {bar} ❌ {nm[:30]} ({err})"); failed.append(futs[fu])
            sys.stdout.flush()
    if failed:
        print(f"\n── 重试 {len(failed)} ──")
        for i,p in enumerate(failed):
            ok,nm,sp,du,err=_sep_one(p)
            if ok: tsec+=sp; ts+=du; print(f"  [{100*(i+1)/len(failed):3.0f}%] ✅ 重试成功  {ft(sp)}  {nm[:30]}")
            else: print(f"  [{100*(i+1)/len(failed):3.0f}%] ❌ 仍失败  {nm[:30]}")
    print(f"\n{'='*60}"); print(f" ✅ 完成 | 音频:{ft(ts)} | 语音:{ft(tsec)}({100*tsec/max(ts,1):.0f}%) | 切片:{sum(1 for _ in SDIR.rglob('*.opus'))}"); print(f"{'='*60}")


def _read_opus(path):
    """通过 ffmpeg 管道读取 opus 为 numpy 数组 (soundfile 不支持 opus)"""
    import subprocess, numpy as np
    r = subprocess.run(
        [FFMPEG, "-i", str(path), "-f", "s16le", "-acodec", "pcm_s16le",
         "-ac", "1", "-ar", "16000", "-"],
        capture_output=True, timeout=30)
    if r.returncode != 0: return np.array([]), 16000
    audio = np.frombuffer(r.stdout, dtype=np.int16).astype(np.float32) / 32768.0
    return audio, 16000


# ===== 阶段3: MLX 串行稳定转录 =====
def stage3():
    print("\n"+"="*60); print(" 阶段 3/5: MLX 转录 ".center(56,"─")); print("="*60)
    import soundfile as sf
    M="/Users/xlzj/.cache/modelscope/hub/mlx-community/whisper-large-v3-mlx"
    from mlx_whisper import load_models; load_models.snapshot_download=lambda *a,**kw:M
    from mlx_whisper.transcribe import transcribe, ModelHolder
    import mlx.core as mx
    # 预加载模型到GPU，路径必须与transcribe传入一致
    print("加载模型到GPU...", end=" ", flush=True)
    ModelHolder.get_model(M, mx.float16)
    print("完成\n")

    dirs=sorted(d for d in SDIR.iterdir() if d.is_dir())
    if not dirs: print("无切片"); return
    nt=len(dirs); nd=sum(1 for d in dirs if (TDIR/f"{d.name}_transcript.json").exists())
    ns_total=sum(1 for d in dirs for _ in d.glob("seg*.opus"))
    print(f"\n文件:{nt} | 已转录:{nd} | 总切片:{ns_total}")
    print("引擎: MLX large-v3 (~9x实时, 串行稳定模式)\n")

    all_segs=[]; ndd=nd; t0=time.time()
    for sd in dirs:
        oj=TDIR/f"{sd.name}_transcript.json"
        if oj.exists():
            with open(oj) as f: all_segs.extend(json.load(f)); ndd+=0
            continue
        slices=sorted(sd.glob("seg*.opus"))
        if not slices: continue
        pg=[]; ns=len(slices); ta=tp=0; last_texts=[]  # 连续重复检测缓冲区
        for j,sp in enumerate(slices):
            print(f"\r  [{ndd:3d}/{nt}] 📝 {j+1}/{ns}切片 {'█'*int(20*(j+1)/ns)+'░'*(20-int(20*(j+1)/ns))}  {sd.name[:25]}",end=""); sys.stdout.flush()
            try:
                audio,sr=_read_opus(str(sp))
                if len(audio)==0: continue
                audio=audio.astype(np.float32)
                t1=time.time()
                r=transcribe(audio,path_or_hf_repo=M,language="zh",fp16=True,verbose=False)
                elapsed=time.time()-t1; ta+=len(audio)/sr; tp+=elapsed
                m=re.search(r'seg\d+_(\d+)_(\d+)',sp.stem); off=int(m.group(1)) if m else 0
                for seg in r.get("segments",[]):
                    txt=seg["text"].strip()
                    # ── 第一层: Whisper 内置质量指标 ──
                    if seg.get("no_speech_prob", 0) > 0.4: continue      # 静音/噪音
                    if seg.get("avg_logprob", -99) < -2.0: continue      # 模型不信
                    if seg.get("compression_ratio", 99) > 3.0: continue  # 过度复读
                    # ── 第二层: 文本规则 ──
                    if not txt or len(txt) < 2: continue
                    # 中文占比: 非中文 > 40% 且短文本 → 可能是英文幻觉
                    cn_chars = len(re.findall(r'[\u4e00-\u9fff]', txt))
                    if cn_chars / max(len(txt), 1) < 0.3 and len(txt) < 15: continue
                    # 单字复读: "龙龙龙" → 丢弃
                    if len(set(txt.replace(" ",""))) <= 2 and len(txt) > 5: continue
                    # 无有效汉字
                    if cn_chars < 2: continue
                    # ── 第三层: 连续重复检测 (防止"明镜与点点栏目"×50) ──
                    last_texts.append(txt)
                    if len(last_texts) > 5: last_texts.pop(0)
                    if len(last_texts) >= 3 and len(set(last_texts[-3:])) == 1: continue
                    pg.append({"start":round(seg["start"]+off,1),"end":round(seg["end"]+off,1),"text":txt,"source":sd.name})
            except: pass
        ndd+=1
        with open(oj,"w") as f: json.dump(pg,f,ensure_ascii=False,indent=2)
        all_segs.extend(pg)
        eta=ft((time.time()-t0)/max(ndd-nd,1)*(nt-ndd))
        print(f"\r  [{ndd:3d}/{nt}] ✅ {len(pg):4d}段  {ta/max(tp,0.1):.0f}x  ETA:{eta}  {sd.name[:25]}"); sys.stdout.flush()
    seen,uni=set(),[]
    for s in all_segs:
        h=hashlib.md5(s["text"].encode()).hexdigest()
        if h not in seen: seen.add(h); uni.append(s)
    sm={"total_segments":len(uni),"total_chars":sum(len(s["text"]) for s in uni),"created":datetime.now().isoformat(),"segments":sorted(uni,key=lambda x:(x["source"],x["start"]))}
    with open(TDIR/"_all_transcripts.json","w") as f: json.dump(sm,f,ensure_ascii=False,indent=2)
    with open(TDIR/"_all_transcripts.txt","w") as f:
        for s in sm["segments"]: f.write(f"[{s['source']} {s['start']:.0f}s] {s['text']}\n")
    print(f"\n{'='*60}"); print(f" ✅ 转录完成 | {len(uni)}段 | {sm['total_chars']}字符"); print(f"{'='*60}")


# ===== 阶段4: 分析 =====
def stage4(streamer="璃奈LNai"):
    print("\n"+"="*60); print(" 阶段 4/5: 对话反推+语气分析 ".center(56,"─")); print("="*60)
    aj=TDIR/"_all_transcripts.json"
    if not aj.exists(): print("无汇总"); return
    with open(aj) as f: data=json.load(f)
    segs=data["segments"]; ftxt="\n".join(f"[{s['start']:.0f}s] {s['text']}" for s in segs)
    # 繁→简转换 (whisper 有时输出繁体)
    from zhconv import convert
    ftxt=convert(ftxt, 'zh-cn')
    print(f"输入: {len(segs)}段, {len(ftxt)}字符")
    print(f"\n  [33%] 语气词...",end=" ")
    tw=["嗯","啊","哦","呀","呢","吧","嘛","哈","嘿","哼","唉","哎","诶","咦","噢","噗","呜","哇","耶","噫","呵呵","哈哈","嘿嘿","嘻嘻","呜呜","啦啦","嘤嘤","呐","咯","哝","嘚","哒","捏"]
    tf={t:ftxt.count(t) for t in tw if ftxt.count(t)>0}
    print("完成\n  高频:","  ".join(f"{t}({c})" for t,c in sorted(tf.items(),key=lambda x:-x[1])[:12]))
    print(f"\n  [66%] 标点...",end=" ")
    pu=["！","？","～","~","…","...","。","，","、","！！","？？","！？"]
    pf={p:ftxt.count(p) for p in pu if ftxt.count(p)>0}
    print("完成\n  标点:",", ".join(f"「{p}」×{c}" for p,c in sorted(pf.items(),key=lambda x:-x[1])[:8]))
    print(f"\n  [100%] 词汇...",end=" ")
    try:
        import jieba
        ws=list(jieba.cut(ftxt)); sw={"的","了","是","我","不","在","有","和","就","都","一","一个","没有","这个","那个","怎么","什么","为什么"}
        fw=[w for w in ws if len(w)>1 and w not in sw]; wf=Counter(fw); bg=Counter(fw[i]+fw[i+1] for i in range(len(fw)-1))
        print("完成\n  词汇:","  ".join(f"{w}({c})" for w,c in wf.most_common(12)))
        print("  组合:","  ".join(f"{b}({c})" for b,c in bg.most_common(8) if c>=2))
    except: print("jieba未安装")
    an={"tone_words":dict(sorted(tf.items(),key=lambda x:-x[1])),"punctuation":dict(sorted(pf.items(),key=lambda x:-x[1])),"total_segments":len(segs),"total_chars":len(ftxt)}
    with open(ODIR/"dialogue_analysis.json","w") as f: json.dump(an,f,ensure_ascii=False,indent=2)
    dp=f"""你是虚拟主播行为分析师。以下是「{streamer}」的直播转录（已滤除音乐段和低质量识别结果）。

## 任务1: 转录纠错（区分口癖与错误）
按以下原则判断每个变形是ASR错误还是故意口癖：
- ✅ 保留为口癖: 谐音且语义可追溯(如"哒"代"的"、"惹"代"了"、"捏"代"呢"、"宁"代"您")，或在转录中高频出现(3次+)且一致的变形
- ❌ 修正为错误: 仅出现1-2次、无意义、与前后文不连贯、明显是英文单词混入(如"confuse""fashion")
- 输出口癖映射表: {{变形词→标准词, 出现次数}}

## 任务2: 对话反推
从主播回应推断弹幕:
主播: [纠错后文本]
弹幕推测: [推测内容]

## 任务3: 人格提取
输出语气词模式、标点习惯、口头禅、典型句式

转录: {ftxt[:15000]}"""
    with open(ODIR/"dialogue_reconstruction_prompt.md","w") as f: f.write(dp)
    print(f"\n  prompt → output/dialogue_reconstruction_prompt.md\n  分析 → output/dialogue_analysis.json")
    return an,dp


# ===== 阶段4.5: LLM纠错 + 对话反推 (输出结构化JSONL) =====
def stage4_5(streamer="璃奈LNai"):
    print("\n"+"="*60); print(" 阶段 4.5/5: LLM 纠错 + 对话反推 ".center(56,"─")); print("="*60)

    all_txt = TDIR / "_all_transcripts.txt"
    if not all_txt.exists(): print("无转录汇总"); return

    with open(all_txt) as f: raw = f.read()
    # 切割为每200行一个batch，防止超出LLM上下文
    lines = raw.split("\n")
    batch_size = 3000
    n_batches = (len(lines) + batch_size - 1) // batch_size

    print(f"总行数: {len(lines)}  |  分 {n_batches} 批处理")
    print(f"输出: output/corrected_dialogues.jsonl\n")

    # 生成处理脚本，供用户发送给 LLM
    for bi in range(n_batches):
        batch = lines[bi*batch_size : (bi+1)*batch_size]
        batch_text = "\n".join(batch)

        prompt = f"""你是虚拟主播「{streamer}」的语言分析师。请逐行处理以下转录文本，输出JSONL格式。

## 纠错规则
1. 修正明显ASR错误，但保留口癖: 谐音且高频(≥3次)→保留，低频无意义→修正
2. 口癖示例: "宁"→"您"、"哒"→"的"、"捏"→"呢"、"惹"→"了"、"不了一点"→保留
3. 若某行明显非主播语音(系统提示、BGM文字、其他说话人)，标记为非主播
4. 英文单词如"confuse""fashion"如无意义则删除

## 输出格式 (每行一个JSON对象)
{{"行号": 原行号, "原始": "原文", "纠错": "修正后", "口癖标记": ["宁→您"], "弹幕推测": "推测的观众弹幕", "非主播": false, "备注": ""}}

## 转录文本 (batch {bi+1}/{n_batches})
{batch_text}
"""
        batch_file = ODIR / f"correct_batch_{bi+1:03d}_prompt.txt"
        with open(batch_file, "w") as f: f.write(prompt)

    # 生成汇总合并脚本提示
    merge_prompt = f"""请将以下 {n_batches} 个批次的JSONL输出合并，去重后统计：
1. 总纠错数
2. 口癖映射表 (变形词→标准词, 出现次数)
3. 标记为非主播的行数
4. 最终生成一份干净的 _corrected_dialogues.jsonl
"""
    with open(ODIR / "_merge_instructions.txt", "w") as f: f.write(merge_prompt)

    print(f"已生成 {n_batches} 个批次文件到 output/correct_batch_*_prompt.txt")
    print(f"请将每个批次发送给LLM，收集JSONL输出合并到 output/corrected_dialogues.jsonl")
    print(f"合并说明: output/_merge_instructions.txt")
def stage5(streamer="璃奈LNai"):
    print("\n"+"="*60); print(" 阶段 5/5: 生成人格 ".center(56,"─")); print("="*60)
    ap=ODIR/"dialogue_analysis.json"; corrected=ODIR/"corrected_dialogues.jsonl"; aj=TDIR/"_all_transcripts.json"
    an={}; tt=""
    if ap.exists():
        with open(ap) as f: an=json.load(f)
    # 优先读取LLM纠错后的文本
    if corrected.exists():
        print("  使用LLM纠错后文本 ✓")
        with open(corrected) as f:
            cl=[json.loads(l) for l in f if l.strip()]
        tt="\n".join(l.get("纠错",l.get("原始","")) for l in cl if not l.get("非主播",False))
    elif aj.exists():
        print("  使用原始转录 (建议先跑阶段4.5)")
        with open(aj) as f:
            tt="\n".join(f"[{s['start']:.0f}s] {s['text']}" for s in json.load(f)["segments"])
    ts=", ".join(f"「{t}」({c})" for t,c in sorted(an.get("tone_words",{}).items(),key=lambda x:-x[1])[:10])
    ps=", ".join(f"「{p}」({c})" for p,c in sorted(an.get("punctuation",{}).items(),key=lambda x:-x[1])[:8])
    print(f"\n  段数:{an.get('total_segments','?')} | 字符:{an.get('total_chars','?')}")
    print(f"  语气:{ts}\n  标点:{ps}")
    pp=f"""你是虚拟主播人格分析师。以下是「{streamer}」数据：

统计: {an.get('total_segments','?')}段, {an.get('total_chars','?')}字符
语气词: {ts}
标点: {ps}

转录节选: {tt[:12000]}

请生成 OpenHanako ishiki.md:
```markdown
# 人格定义
- 你是{streamer}，[一句话人设]
- 说话语气：[...]
- 常用口头禅：[3-5个]
- 典型句式：[2-3个]
- 常用语气词：[3-5个]
- 标点习惯：[...]
- 被夸奖/送礼时：[...]
- 被吐槽/捣乱时：[...]
- 开场/关播语：[...]
- 称呼观众：[...]
- 自称：[...]
- 禁止句式：[...]
- 口癖保留说明：[哪些表达保留原生风格]
- 口癖映射表: [{{变形词→标准词, 出现次数}}，如宁→您(15次)]
```"""
    with open(ODIR/"personality_prompt.md","w") as f: f.write(pp)
    with open(ODIR/"identity_draft.md","w") as f: f.write(f"# {streamer}\n{streamer}的虚拟AI分身。\n")
    print(f"\n{'='*60}"); print(f" ✅ 完成 | personality_prompt.md → LLM → ishiki.md"); print(f"{'='*60}")


# ===== main =====
if __name__=="__main__":
    p=argparse.ArgumentParser(description="Lnai Pipeline v4")
    sp=p.add_subparsers(dest="cmd")
    sp.add_parser("separate"); sp.add_parser("transcribe")
    x=sp.add_parser("dialogue"); x.add_argument("--streamer",default="璃奈LNai")
    x=sp.add_parser("correct"); x.add_argument("--streamer",default="璃奈LNai")
    x=sp.add_parser("personality"); x.add_argument("--streamer",default="璃奈LNai")
    x=sp.add_parser("all"); x.add_argument("--streamer",default="璃奈LNai")
    args=p.parse_args()
    if not args.cmd: p.print_help(); exit()
    os.environ['PATH']=str(Path(FFMPEG).parent)+':'+os.environ.get('PATH','')
    st=getattr(args,'streamer','璃奈LNai')
    {"separate":stage2,"transcribe":stage3,"dialogue":lambda:stage4(st),
     "correct":lambda:stage4_5(st),"personality":lambda:stage5(st),
     "all":lambda:(stage2(),stage3(),stage4(st),stage5(st))}[args.cmd]()
