# MultiPA Web Wrapper

这个目录给现有 `MultiPA` 推理代码加了一层最小 Web 包装，不改原始模型和脚本。

## 目录

- `backend/app.py`: FastAPI 后端
- `backend/requirements.txt`: Web 层额外依赖
- `frontend/index.html`: 单页前端
- `start_backend_wsl.sh`: WSL 启动脚本

## 运行前提

1. 先按仓库根目录 `README.md` 准备好原始 MultiPA 依赖和模型文件。
2. 后端建议运行在带 GPU 的 WSL 环境里。
3. 这个最小版目前只支持上传 `.wav` 文件。

## 在 WSL 中启动

从仓库根目录执行：

```bash
cd /mnt/d/研究生/智能体/MultiPA

~/miniconda3/bin/conda run --no-capture-output -n multipa \
  python -m pip install -r webapp/backend/requirements.txt

~/miniconda3/bin/conda run --no-capture-output -n multipa \
  python -m uvicorn webapp.backend.app:app --host 0.0.0.0 --port 8000
```

或者直接用脚本：

```bash
chmod +x webapp/start_backend_wsl.sh
./webapp/start_backend_wsl.sh
```

如果你想直接复用 `D:\研究生\coze\科大讯飞\eval_au.py` 里现在那组
`BASE_URL / MODEL / API_KEY`，可以用这个脚本：

```bash
chmod +x webapp/start_backend_wsl_from_eval_au.sh
./webapp/start_backend_wsl_from_eval_au.sh
```

它会默认读取：

```text
/mnt/d/研究生/coze/科大讯飞/eval_au.py
```

如果你的 `eval_au.py` 路径变了，可以覆盖：

```bash
MULTIPA_EVAL_AU_PATH=/mnt/d/你的路径/eval_au.py ./webapp/start_backend_wsl_from_eval_au.sh
```

然后在 Windows 浏览器中打开：

```text
http://localhost:8000
```

## 环境变量

### MultiPA 模型路径

如果模型路径不是默认值，可以设置：

```bash
export MULTIPA_FAIRSEQ_BASE_MODEL=/mnt/d/研究生/智能体/MultiPA/fairseq_hubert/hubert_base_ls960.pt
export MULTIPA_FAIRSEQ_ROBERTA=/mnt/d/研究生/智能体/MultiPA/fairseq_roberta
export MULTIPA_CKPTDIR=/mnt/d/研究生/智能体/MultiPA/model_assessment
export MULTIPA_LOCAL_MODEL_CACHE=~/.cache/multipa_web_models
export MULTIPA_EAGER_LOAD=1
```

说明：

- `MULTIPA_EAGER_LOAD=1` 会在服务启动时直接加载模型；不设置则在首次调用时懒加载。
- `MULTIPA_HF_OFFLINE=1` 默认开启。包装层会强制 `HF_HUB_OFFLINE=1` 和 `TRANSFORMERS_OFFLINE=1`，优先只读 WSL 本地缓存，不去请求 Hugging Face。
- 由于仓库里的 `model_assessment.py` 直接写了 `.cuda()`，这个包装默认要求 GPU 可用；如果 WSL 里没有 CUDA，后端会在加载时直接报错。

### 大模型反馈

本地 MultiPA 分数生成后，包装层可以把评分和转写组织成 prompt，再调用 OpenAI 兼容接口生成中文发音反馈。

启用条件：

```bash
export MULTIPA_LLM_API_KEY=你的密钥
export MULTIPA_LLM_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
export MULTIPA_LLM_MODEL=qwen3-omni-flash
```

可选参数：

```bash
export MULTIPA_ENABLE_LLM_FEEDBACK=1
export MULTIPA_LLM_TIMEOUT_SEC=120
export MULTIPA_LLM_TEMPERATURE=0.4
```

如果只想跑本地 MultiPA 分数，不调用大模型：

```bash
export MULTIPA_ENABLE_LLM_FEEDBACK=0
```

如果你已经在 `eval_au.py` 里维护这些值，更推荐直接用：

```bash
./webapp/start_backend_wsl_from_eval_au.sh
```

## 接口

- `GET /api/health`: 查看后端和模型加载状态
- `POST /api/load`: 手动预加载模型
- `POST /api/predict`: 上传 `multipart/form-data`

`GET /api/health` 会包含：

- `load_state.state`: `idle` / `loading` / `loaded` / `error`
- `load_state.stage`: 当前加载阶段
- `load_state.started_at` / `updated_at` / `finished_at`
- `config.llm_feedback_enabled`
- `config.llm_feedback_configured`
- `config.llm_model`
- `config.llm_base_url`

`POST /api/predict` 表单字段：

- `file`: `.wav` 文件
- `reference_text`: 可选。留空时按 open-response；填写时尝试 short-audio closed-response

`POST /api/predict` 返回里新增：

- `result.llm_feedback.status`: `ok` / `not_configured` / `disabled` / `error`
- `result.llm_feedback.text`: 当 `status=ok` 时返回大模型生成的中文发音反馈

## 限制

- 不改原始源码，所以这里没有把模型推理改造成真正的服务化代码。
- closed-response 只对短音频做了最小支持；长音频更稳妥的方式还是走 open-response。
- 首次加载模型会很慢，而且可能先把 `/mnt/d/...` 下的大模型复制到 WSL 本地缓存目录。

首次加载时通常会依次做这些事：

1. 把 `/mnt/d/...` 下的大模型复制到 `~/.cache/multipa_web_models`
2. 加载 `RoBERTa`
3. 加载 `Whisper sentence model`
4. 加载 `Whisper word model`
5. 加载 `Charsiu forced aligner`
6. 加载 `HuBERT`
7. 恢复 `MultiPA assessment checkpoint`

如果只是先想把服务跑通、缩短首次等待时间，可以临时把句级 Whisper 模型调小：

```bash
export MULTIPA_WHISPER_SENTENCE_MODEL=base.en
```

或者：

```bash
export MULTIPA_WHISPER_SENTENCE_MODEL=small.en
```

这会影响识别效果，但能显著缩短首次加载和推理时间。

## 常见问题

### `No module named 'fairseq'`

这通常不是 MultiPA 本身坏了，而是 Web 服务没跑在 `multipa` 环境里。先检查：

```bash
~/miniconda3/bin/conda run --no-capture-output -n multipa python - <<'PY'
import sys
import fairseq, torch, whisper
print(sys.executable)
print("fairseq ok")
print("torch cuda:", torch.cuda.is_available())
print("whisper ok")
PY
```

如果这段能过，就用：

```bash
~/miniconda3/bin/conda run --no-capture-output -n multipa \
  python -m uvicorn webapp.backend.app:app --host 0.0.0.0 --port 8000
```

不要用系统 `/usr/bin/python3`。

### 终端里出现 `requesting HEAD https://huggingface.co/charsiu/...`

这通常不是本地模型不存在，而是 `transformers/huggingface_hub` 还在做联网探测。这个包装层默认已经切到离线模式；请用：

```bash
./webapp/start_backend_wsl.sh
```

或者手动确认：

```bash
export MULTIPA_HF_OFFLINE=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
```

再启动服务。
