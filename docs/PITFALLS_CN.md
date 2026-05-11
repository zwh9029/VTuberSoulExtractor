# 踩坑记录

## 1. ffmpeg 获取

**问题**: macOS 不自带 ffmpeg，brew 国内被墙，evermeet.cx 无法访问。

**解决**: `imageio-ffmpeg` 包自带静态编译的 ffmpeg 二进制 (arm64)：

```bash
/usr/bin/pip3 install -i https://pypi.tuna.tsinghua.edu.cn/simple imageio-ffmpeg
FFMPEG=$(python3 -c "import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())")
```

---

## 2. inaSpeechSegmenter 兼容性

inaSpeechSegmenter 是 2023 年停更的项目，在 numpy >= 1.25 和 Keras/新 TF 下有多处兼容性问题。

### 修复 2.1: `numpy.lib.pad` 已移除

文件: `.../inaSpeechSegmenter/sidekit_mfcc.py` 行 279, 283

```python
# 修改前
numpy.lib.pad(sig, c, 'constant', constant_values=(0,))
# 修改后
numpy.pad(sig, c, 'constant', constant_values=(0,))
```

### 修复 2.2: `np.vstack` 不接受生成器

文件: `.../pyannote/algorithms/utils/viterbi.py` 行 86, 95

```python
# 修改前
return np.vstack(np.tile(e, (c, 1)) for e, c in ...)
# 修改后
return np.vstack([np.tile(e, (c, 1)) for e, c in ...])
```

### 修复 2.3: Keras 输入维度不匹配

文件: `.../inaSpeechSegmenter/segmenter.py` 行 151

```python
# 修改前
rawpred = self.nn.predict(batch, ...)
# 修改后
batch = np.expand_dims(batch, 1)  # (32,68,21) -> (32,1,68,21)
rawpred = self.nn.predict(batch, ...)
```

### 修复 2.4: 空数组 mean 报警

文件: `.../inaSpeechSegmenter/segmenter.py` 行 52

```python
# 修改前
threshold = np.mean(loge[np.isfinite(loge)]) + np.log(ratio)
# 修改后
finite_loge = loge[np.isfinite(loge)]
threshold = np.mean(finite_loge) + np.log(ratio) if len(finite_loge) > 0 else -np.inf
```

---

## 3. MLX-Whisper 模型下载

**问题**: HuggingFace 被墙，无法自动下载模型。

**解决**: 从 ModelScope 下载：

```bash
/usr/bin/pip3 install -i https://pypi.tuna.tsinghua.edu.cn/simple modelscope
python3 -c "
from modelscope import snapshot_download
snapshot_download('mlx-community/whisper-large-v3-mlx',
                   cache_dir='~/.cache/modelscope/hub')
"
```

Pipeline 中 monkey-patch：

```python
from mlx_whisper import load_models
load_models.snapshot_download = lambda repo_id, **kw: LOCAL_MODEL_PATH
```

---

## 4. MLX-Whisper 多线程段错误

**问题**: `ThreadPoolExecutor` 多线程并发访问 MLX/Metal GPU 导致 SIGSEGV。

**解决**: 改用串行模式。MLX 内部已充分利用 GPU 并行，单线程也能达到 ~9x 实时。

---

## 5. soundfile 无法读取 opus

**问题**: `soundfile.read("file.opus")` 返回错误音频数据，导致 whisper 处理帧数异常暴增。

**解决**: 用 ffmpeg 管道解码：

```python
def _read_opus(path):
    r = subprocess.run([FFMPEG, "-i", path, "-f", "s16le",
        "-acodec", "pcm_s16le", "-ac", "1", "-ar", "16000", "-"],
        capture_output=True)
    return np.frombuffer(r.stdout, dtype=np.int16).astype(np.float32) / 32768.0
```

---

## 6. Python SSL 问题

**问题**: 用户目录下的 `pip3` 指向 Python 3.12 的无 SSL 版本。

**解决**: 始终使用系统 Python: `/usr/bin/python3` 和 `/usr/bin/pip3`。

---

## 7. ProcessPoolExecutor 僵尸进程

**问题**: 崩溃后留下多个 `spawn_main` 子进程，每个占用 ~5GB 内存。

**解决**: `pkill -9 -f spawn_main`。阶段3 最终改用串行模式。

---

## 8. DeepSeek V4 Pro thinking 模式慢

**问题**: 纠错请求每次触发 reasoning，速度极慢。

**解决**: 改用 `deepseek-v4-flash`，速度快 5x 且更便宜。
