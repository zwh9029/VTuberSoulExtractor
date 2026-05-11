# Pitfalls & Fixes

## 1. Getting ffmpeg

**Problem**: macOS has no ffmpeg by default. Homebrew blocked in China. evermeet.cx inaccessible.

**Fix**: `imageio-ffmpeg` bundles a static ffmpeg binary for arm64:

```bash
/usr/bin/pip3 install -i https://pypi.tuna.tsinghua.edu.cn/simple imageio-ffmpeg
FFMPEG=$(python3 -c "import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())")
```

---

## 2. inaSpeechSegmenter Compatibility

inaSpeechSegmenter (last release 2023) breaks on numpy >= 1.25 and newer Keras. Four fixes needed:

### Fix 2.1: `numpy.lib.pad` removed

File: `.../inaSpeechSegmenter/sidekit_mfcc.py` lines 279, 283

```python
# Before
numpy.lib.pad(sig, c, 'constant', constant_values=(0,))
# After
numpy.pad(sig, c, 'constant', constant_values=(0,))
```

### Fix 2.2: `np.vstack` rejects generators

File: `.../pyannote/algorithms/utils/viterbi.py` lines 86, 95

```python
# Before
return np.vstack(np.tile(e, (c, 1)) for e, c in ...)
# After
return np.vstack([np.tile(e, (c, 1)) for e, c in ...])
```

### Fix 2.3: Keras input rank mismatch

File: `.../inaSpeechSegmenter/segmenter.py` line 151

```python
# Before
rawpred = self.nn.predict(batch, ...)
# After
batch = np.expand_dims(batch, 1)  # (32,68,21) -> (32,1,68,21)
rawpred = self.nn.predict(batch, ...)
```

### Fix 2.4: Empty array mean warning

File: `.../inaSpeechSegmenter/segmenter.py` line 52

```python
# Before
threshold = np.mean(loge[np.isfinite(loge)]) + np.log(ratio)
# After
finite_loge = loge[np.isfinite(loge)]
threshold = np.mean(finite_loge) + np.log(ratio) if len(finite_loge) > 0 else -np.inf
```

---

## 3. MLX-Whisper Model Download

**Problem**: HuggingFace blocked in China. `mlx-whisper` auto-download fails.

**Fix**: Download from ModelScope:

```bash
/usr/bin/pip3 install -i https://pypi.tuna.tsinghua.edu.cn/simple modelscope
python3 -c "
from modelscope import snapshot_download
snapshot_download('mlx-community/whisper-large-v3-mlx',
                   cache_dir='~/.cache/modelscope/hub')
"
```

Monkey-patch in pipeline:

```python
from mlx_whisper import load_models
load_models.snapshot_download = lambda repo_id, **kw: LOCAL_MODEL_PATH
```

---

## 4. MLX-Whisper Thread Crash

**Problem**: `ThreadPoolExecutor` + MLX causes SIGSEGV (Metal GPU not thread-safe).

**Fix**: Use serial mode. MLX internally parallelizes on GPU, ~9x realtime.

---

## 5. soundfile Cannot Read Opus

**Problem**: `soundfile.read("file.opus")` corrupts audio, causing whisper phantom frames.

**Fix**: Decode via ffmpeg pipe:

```python
def _read_opus(path):
    r = subprocess.run([FFMPEG, "-i", path, "-f", "s16le",
        "-acodec", "pcm_s16le", "-ac", "1", "-ar", "16000", "-"],
        capture_output=True)
    return np.frombuffer(r.stdout, dtype=np.int16).astype(np.float32) / 32768.0
```

---

## 6. Python SSL Not Available

**Problem**: User `pip3` points to Python 3.12 built without SSL.

**Fix**: Always use `/usr/bin/python3` and `/usr/bin/pip3`.

---

## 7. ProcessPoolExecutor Zombies

**Problem**: Crashed ProcessPoolExecutor leaves zombie workers (~5GB each).

**Fix**: `pkill -9 -f spawn_main`. Stage 3 now uses serial mode.

---

## 8. DeepSeek V4 Pro Slow

**Problem**: `deepseek-v4-pro` triggers reasoning on every request.

**Fix**: Use `deepseek-v4-flash` for correction tasks. 5x faster, cheaper.
