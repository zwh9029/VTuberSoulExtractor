# VTuberSoulExtractor — 虚拟主播灵魂提取器

从 Bilibili 录播视频中自动提取虚拟主播的人格特征，输出 [OpenHanako](https://github.com/liliMozi/openhanako) 兼容的 `ishiki.md` 人格文件。

[English](README.md)

## 原理

```
B站录播 → yt-dlp 下载 → inaSpeechSegmenter 分离语音/音乐
  → MLX-Whisper 语音转文字 → 繁简统一 → 质量过滤
    → LLM 纠错+对话反推 → 语气/标点/口癖分析
      → 生成 ishiki.md 人格文件
```

## 适用场景

面向**虚拟主播（VTuber）爱好者**。输入数月甚至数年的 Bilibili 录播视频：

| 步骤 | 工具 | 产出 |
|------|------|------|
| 过滤唱歌 | inaSpeechSegmenter | 纯语音片段 |
| 转录 | MLX-Whisper large-v3 | 18.7万条对话 |
| 清洗 | 规则+LLM | ASR纠错后文本 |
| 分析 | 统计+LLM | 语气词/标点/口癖 |
| 生成 | LLM | OpenHanako ishiki.md |

## 硬件要求

| | 最低 | 推荐 |
|---|------|------|
| CPU | Apple M1 | M1 Max 以上 |
| 内存 | 16GB | 64GB |
| 磁盘 | 20GB | 50GB+ |

## 快速开始

```bash
# 1. 安装依赖
/usr/bin/pip3 install -i https://pypi.tuna.tsinghua.edu.cn/simple \
  numpy soundfile tqdm jieba zhconv librosa mlx-whisper \
  inaSpeechSegmenter yt-dlp openai imageio-ffmpeg modelscope

# 2. 下载 MLX 模型 (ModelScope, 国内可用)
python3 -c "
from modelscope import snapshot_download
snapshot_download('mlx-community/whisper-large-v3-mlx',
                   cache_dir='~/.cache/modelscope/hub')
"

# 3. 修复 inaSpeechSegmenter 兼容性 (见 docs/PITFALLS_CN.md)

# 4. 下载录播
yt-dlp -x --audio-format m4a \
  -o "data/videos/BV号_p%(playlist_index)02d.%(ext)s" \
  "https://www.bilibili.com/video/BV号"

# 5. 运行管线
python3 src/pipeline.py separate      # 阶段2: 语音音乐分离
python3 src/pipeline.py transcribe    # 阶段3: 转录
python3 src/convert_t2s.py            # 繁→简
python3 src/clean_transcripts.py      # 质量过滤
python3 src/pipeline.py dialogue      # 阶段4: 分析
python3 src/pipeline.py correct       # 阶段4.5: LLM纠错
python3 src/auto_correct.py --api-key KEY --model deepseek-v4-flash
python3 src/pipeline.py personality   # 阶段5: 生成人格
```

## 管线阶段

| 阶段 | 命令 | 说明 |
|:---:|------|------|
| 1 | `yt-dlp` | 下载 Bilibili 录播合集 |
| 2 | `separate` | inaSpeechSegmenter 语音/音乐分离 |
| 3 | `transcribe` | MLX-Whisper large-v3 语音转文字 |
| — | `convert_t2s` | 繁体→简体 |
| — | `clean` | 去重、去BGM残片 |
| 4 | `dialogue` | 语气词、标点、词汇统计 |
| 4.5 | `correct` | LLM 批量纠错 + 对话反推 |
| 5 | `personality` | 生成 OpenHanako 人格 prompt |

## 实测数据

| 指标 | 数值 |
|------|-------|
| 源素材 | 8个B站录播合集 (331小时) |
| 语音 | 143.6小时 (43.4%) |
| 转录段 | 187,632 条 |
| 纠错 | 452处 (22.1%) |
| 口癖 | 宁→您(10次), 捏→呢(3次), 不了一点(358次) |

## 目录结构

```
VTuberSoulExtractor/
├── src/
│   ├── pipeline.py           # 主管线
│   ├── clean_transcripts.py  # 质量过滤
│   ├── convert_t2s.py        # 繁→简
│   └── auto_correct.py       # LLM批量纠错
├── data/                     # 运行时数据
├── docs/
│   ├── PITFALLS.md
│   └── PITFALLS_CN.md
├── README.md
├── README_CN.md
├── requirements.txt
└── .gitignore
```

## 致谢

- [inaSpeechSegmenter](https://github.com/ina-foss/inaSpeechSegmenter) — 语音/音乐分类
- [mlx-whisper](https://github.com/ml-explore/mlx-examples/tree/main/whisper) — MLX 加速转录
- [OpenHanako](https://github.com/liliMozi/openhanako) — 人格目标平台
- DeepSeek V4 Flash — LLM 纠错

## License

MIT
