import argparse
import datetime as dt
import importlib
import json
import os
import sys
import threading
import uuid
from pathlib import Path
from typing import Any, Dict, Optional
from urllib import error as urllib_error
from urllib import request as urllib_request

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from starlette.concurrency import run_in_threadpool


REPO_ROOT = Path(__file__).resolve().parents[2]
FRONTEND_INDEX = REPO_ROOT / "webapp" / "frontend" / "index.html"
TMP_DIR = REPO_ROOT / "webapp" / "tmp"
UPLOAD_DIR = TMP_DIR / "uploads"

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def configure_local_model_env() -> None:
    # This wrapper is intended to reuse already-cached local models in WSL.
    # Avoid network probes to Hugging Face Hub during from_pretrained().
    if os.getenv("MULTIPA_HF_OFFLINE", "1").strip().lower() in {"1", "true", "yes", "on"}:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
        os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
        os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
        os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")


configure_local_model_env()


app = FastAPI(title="MultiPA Web Wrapper", version="0.1.0")

_runtime_lock = threading.Lock()
_inference_lock = threading.Lock()
_load_state_lock = threading.Lock()
_runtime: Optional[Dict[str, Any]] = None
_runtime_module: Any = None
_load_error: Optional[str] = None
_load_thread: Optional[threading.Thread] = None
_load_state: Dict[str, Any] = {
    "state": "idle",
    "stage": "Not started",
    "started_at": None,
    "updated_at": None,
    "finished_at": None,
    "error": None,
}


def env_flag(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def env_text(name: str, default: str = "") -> str:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip()


def env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def build_model_args() -> argparse.Namespace:
    return argparse.Namespace(
        fairseq_base_model=os.getenv(
            "MULTIPA_FAIRSEQ_BASE_MODEL",
            str(REPO_ROOT / "fairseq_hubert" / "hubert_base_ls960.pt"),
        ),
        fairseq_roberta=os.getenv(
            "MULTIPA_FAIRSEQ_ROBERTA",
            str(REPO_ROOT / "fairseq_roberta"),
        ),
        ckptdir=os.getenv(
            "MULTIPA_CKPTDIR",
            str(REPO_ROOT / "model_assessment"),
        ),
        whisper_sentence_model=os.getenv(
            "MULTIPA_WHISPER_SENTENCE_MODEL",
            "medium.en",
        ),
        whisper_word_model=os.getenv(
            "MULTIPA_WHISPER_WORD_MODEL",
            "base.en",
        ),
        local_model_cache=os.getenv(
            "MULTIPA_LOCAL_MODEL_CACHE",
            "~/.cache/multipa_web_models",
        ),
    )


def build_llm_feedback_config() -> Dict[str, Any]:
    api_key = env_text("MULTIPA_LLM_API_KEY")
    base_url = env_text("MULTIPA_LLM_BASE_URL")
    model = env_text("MULTIPA_LLM_MODEL")
    enabled = env_flag("MULTIPA_ENABLE_LLM_FEEDBACK", default=True)
    timeout_sec = env_float("MULTIPA_LLM_TIMEOUT_SEC", default=120.0)

    return {
        "enabled": enabled,
        "configured": bool(api_key and base_url and model),
        "api_key": api_key,
        "base_url": base_url,
        "model": model,
        "timeout_sec": timeout_sec,
    }


def now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).astimezone().isoformat(timespec="seconds")


def set_load_state(
    *,
    state: Optional[str] = None,
    stage: Optional[str] = None,
    error: Optional[str] = None,
    reset_times: bool = False,
    finish: bool = False,
) -> None:
    with _load_state_lock:
        if reset_times:
            _load_state["started_at"] = now_iso()
            _load_state["finished_at"] = None
        if state is not None:
            _load_state["state"] = state
        if stage is not None:
            _load_state["stage"] = stage
        _load_state["error"] = error
        _load_state["updated_at"] = now_iso()
        if finish:
            _load_state["finished_at"] = _load_state["updated_at"]


def get_load_state() -> Dict[str, Any]:
    with _load_state_lock:
        state = dict(_load_state)
    state["thread_alive"] = _load_thread is not None and _load_thread.is_alive()
    return state


def runtime_status() -> Dict[str, Any]:
    args = build_model_args()
    loaded = _runtime is not None
    device = None
    model_paths = None
    if loaded:
        device = str(_runtime["device"])
        model_paths = _runtime.get("local_paths")

    return {
        "loaded": loaded,
        "load_error": _load_error,
        "device": device,
        "repo_root": str(REPO_ROOT),
        "upload_dir": str(UPLOAD_DIR),
        "python_executable": sys.executable,
        "python_version": sys.version,
        "load_state": get_load_state(),
        "config": {
            "fairseq_base_model": args.fairseq_base_model,
            "fairseq_roberta": args.fairseq_roberta,
            "ckptdir": args.ckptdir,
            "whisper_sentence_model": args.whisper_sentence_model,
            "whisper_word_model": args.whisper_word_model,
            "local_model_cache": args.local_model_cache,
            "eager_load": env_flag("MULTIPA_EAGER_LOAD", default=False),
            "hf_offline": env_flag("MULTIPA_HF_OFFLINE", default=True),
            "llm_feedback_enabled": build_llm_feedback_config()["enabled"],
            "llm_feedback_configured": build_llm_feedback_config()["configured"],
            "llm_model": build_llm_feedback_config()["model"],
            "llm_base_url": build_llm_feedback_config()["base_url"],
        },
        "model_paths": model_paths,
    }


def ensure_runtime() -> Dict[str, Any]:
    global _runtime
    global _runtime_module
    global _load_error

    if _runtime is not None:
        return _runtime

    with _runtime_lock:
        if _runtime is not None:
            return _runtime

        _load_error = None
        try:
            set_load_state(state="loading", stage="Importing MultiPA runtime", error=None, reset_times=True)
            module = importlib.import_module("run_selected_multipa")

            args = build_model_args()

            set_load_state(stage="Copying model files from /mnt into local WSL cache if needed")
            local_paths = module.ensure_local_model_paths(args)

            set_load_state(stage="Loading RoBERTa word model")
            word_model = module.RobertaModel.from_pretrained(local_paths["fairseq_roberta"], checkpoint_file="model.pt")
            word_model.eval()

            set_load_state(stage=f"Loading Whisper sentence model: {args.whisper_sentence_model}")
            whisper_model_s = module.whisper.load_model(args.whisper_sentence_model)

            set_load_state(stage=f"Loading Whisper word model: {args.whisper_word_model}")
            whisper_model_w = module.whisper.load_model(args.whisper_word_model)

            set_load_state(stage="Loading Charsiu forced aligner")
            alignment_model = module.charsiu_forced_aligner(aligner="charsiu/en_w2v2_fc_10ms")

            device = module.torch.device("cuda" if module.torch.cuda.is_available() else "cpu")
            if getattr(device, "type", str(device)) != "cuda":
                raise RuntimeError(
                    "The current MultiPA inference code requires CUDA in this repo. "
                    "Run the backend inside a GPU-enabled WSL environment."
                )

            set_load_state(stage="Loading HuBERT encoder")
            ssl_model, _, _ = module.fairseq.checkpoint_utils.load_model_ensemble_and_task(
                [local_paths["fairseq_base_model"]]
            )
            ssl_model = ssl_model[0]

            set_load_state(stage="Restoring MultiPA assessment checkpoint")
            assessment_model = module.PronunciationPredictor(
                ssl_model,
                module.SSL_OUT_DIM,
                module.TEXT_OUT_DIM,
            ).to(device)
            assessment_model.eval()
            assessment_model.load_state_dict(
                module.torch.load(
                    os.path.join(local_paths["ckptdir"], "PRO", "best"),
                    map_location=device,
                )
            )

            runtime = {
                "word_model": word_model,
                "whisper_model_s": whisper_model_s,
                "whisper_model_w": whisper_model_w,
                "alignment_model": alignment_model,
                "assessment_model": assessment_model,
                "device": device,
                "local_paths": local_paths,
            }

            device = getattr(runtime["device"], "type", str(runtime["device"]))
            _runtime_module = module
            _runtime = runtime
            set_load_state(state="loaded", stage="Models ready", error=None, finish=True)
            return _runtime
        except Exception as exc:
            _load_error = repr(exc)
            set_load_state(state="error", stage="Load failed", error=_load_error, finish=True)
            raise


def background_load_target() -> None:
    try:
        ensure_runtime()
    except Exception:
        pass


def start_background_load() -> None:
    global _load_thread

    if _runtime is not None:
        return
    if _load_thread is not None and _load_thread.is_alive():
        return

    with _load_state_lock:
        if _load_thread is not None and _load_thread.is_alive():
            return
        _load_thread = threading.Thread(target=background_load_target, daemon=True, name="multipa-loader")
        _load_thread.start()


def save_upload(file: UploadFile) -> Path:
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    suffix = Path(file.filename or "").suffix or ".wav"
    target = UPLOAD_DIR / f"{uuid.uuid4().hex}{suffix}"
    with target.open("wb") as f:
        while True:
            chunk = file.file.read(1024 * 1024)
            if not chunk:
                break
            f.write(chunk)
    return target


def format_score(value: Any) -> str:
    try:
        return f"{float(value):.2f}"
    except (TypeError, ValueError):
        return "-"


def collect_ranked_word_scores(result: Dict[str, Any], limit: int = 8) -> list[Dict[str, Any]]:
    words = result.get("word_text") or []
    word_total = result.get("word_total") or []
    word_mdd_prob = result.get("word_mdd_prob") or []

    rows = []
    for idx, word in enumerate(words):
        try:
            total_value = float(word_total[idx]) if idx < len(word_total) else None
        except (TypeError, ValueError):
            total_value = None
        try:
            mdd_value = (
                float(word_mdd_prob[idx]) if idx < len(word_mdd_prob) else None
            )
        except (TypeError, ValueError):
            mdd_value = None

        rows.append(
            {
                "index": idx,
                "word": word,
                "mdd_prob": mdd_value,
                "total": total_value,
            }
        )

    rows.sort(key=lambda item: (item["total"] is None, item["total"] if item["total"] is not None else 9999.0))
    return rows[:limit]


def build_llm_feedback_prompt(
    result: Dict[str, Any],
    reference_text: str,
    filename: str,
) -> Dict[str, str]:
    mode = result.get("mode", "open")
    reference_text = reference_text.strip()
    ranked_words = collect_ranked_word_scores(result)
    if ranked_words:
        word_lines = "\n".join(
            [
                f"- #{row['index']:02d} {row['word']}: total={format_score(row['total'])}, "
                f"mdd_prob={format_score(row['mdd_prob'])}"
                for row in ranked_words
            ]
        )
    else:
        word_lines = "- 无逐词评分数据"

    system_prompt = """
你是一位专业且友善的英语发音教练。
你会收到一个本地英语发音评测模型的输出结果，请基于这些结果给学生写中文反馈。

要求：
- 只能依据提供的评分、转写和逐词结果做判断，不要虚构没有给出的细节。
- 不要使用音标、IPA、斜杠读音或拼音式标注。
- 语气要具体、清晰、鼓励式，适合直接展示给学生。
- 优先指出最影响可懂度和最值得优先练习的问题。
- 如果输入是 open-response 且没有参考文本，要明确说明你是根据识别文本和模型评分推断。

请按下面结构输出：
1. 总体评价
2. 主要问题（最多 3 条）
3. 优先练习的单词或片段（结合低分项给建议）
4. 跟读建议
5. 收尾鼓励
""".strip()

    user_prompt = f"""
下面是一次英语发音评测的结构化结果。

任务模式: {mode}
输入文件: {filename}
参考文本: {reference_text if reference_text else "未提供参考文本"}
句子转写 transcript_S: {result.get("transcript_S", "")}
词级转写 transcript_W: {result.get("transcript_W", "")}

评分说明：
- 句子和单词总分范围为 0-10，音素准确度范围为 0-2，越高越好。
- word_mdd_prob 越高，表示该词越可能存在发音错误。

句子级评分：
- accuracy: {format_score((result.get("utterance_scores") or {}).get("accuracy"))}
- completeness: {format_score((result.get("utterance_scores") or {}).get("completeness"))}
- fluency: {format_score((result.get("utterance_scores") or {}).get("fluency"))}
- prosodic: {format_score((result.get("utterance_scores") or {}).get("prosodic"))}
- total: {format_score((result.get("utterance_scores") or {}).get("total"))}

优先关注的低分词：
{word_lines}

请直接输出给学生看的反馈，不要解释你的推理过程。
""".strip()

    return {"system": system_prompt, "user": user_prompt}


def extract_chat_text(response_json: Dict[str, Any]) -> str:
    choices = response_json.get("choices") or []
    if not choices:
        return ""
    message = (choices[0] or {}).get("message") or {}
    content = message.get("content")
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and "text" in item:
                parts.append(str(item["text"]))
        return "".join(parts).strip()
    return ""


def request_llm_feedback(
    result: Dict[str, Any],
    reference_text: str,
    filename: str,
) -> Dict[str, Any]:
    cfg = build_llm_feedback_config()
    if not cfg["enabled"]:
        return {"status": "disabled"}
    if not cfg["configured"]:
        return {
            "status": "not_configured",
            "message": "Set MULTIPA_LLM_API_KEY, MULTIPA_LLM_BASE_URL, and MULTIPA_LLM_MODEL to enable LLM feedback.",
        }

    prompts = build_llm_feedback_prompt(result, reference_text, filename)
    payload = {
        "model": cfg["model"],
        "messages": [
            {"role": "system", "content": prompts["system"]},
            {"role": "user", "content": prompts["user"]},
        ],
        "temperature": env_float("MULTIPA_LLM_TEMPERATURE", default=0.4),
    }

    url = cfg["base_url"].rstrip("/") + "/chat/completions"
    req = urllib_request.Request(
        url,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {cfg['api_key']}",
            "Content-Type": "application/json",
        },
        method="POST",
    )

    try:
        with urllib_request.urlopen(req, timeout=cfg["timeout_sec"]) as resp:
            body = resp.read().decode("utf-8")
        response_json = json.loads(body)
        feedback_text = extract_chat_text(response_json)
        if not feedback_text:
            raise RuntimeError("LLM returned no text content.")
        return {
            "status": "ok",
            "text": feedback_text,
            "model": cfg["model"],
            "base_url": cfg["base_url"],
            "usage": response_json.get("usage"),
        }
    except urllib_error.HTTPError as exc:
        try:
            err_body = exc.read().decode("utf-8", errors="ignore")
        except Exception:
            err_body = repr(exc)
        return {"status": "error", "error": f"HTTP {exc.code}: {err_body}"}
    except Exception as exc:
        return {"status": "error", "error": repr(exc)}


def predict_short_closed(upload_path: Path, reference_text: str, runtime: Dict[str, Any]) -> Dict[str, Any]:
    module = _runtime_module

    wav, sr = module.torchaudio.load(str(upload_path))
    if sr != module.SAMPLE_RATE:
        transform = module.torchaudio.transforms.Resample(sr, module.SAMPLE_RATE)
        wav = transform(wav)

    if wav.shape[0] != 1:
        wav = module.torch.mean(wav, 0)

    wav = module.torch.reshape(wav, (-1,))
    if wav.shape[0] >= module.SAMPLE_RATE * 15:
        raise ValueError("Closed mode in this web wrapper only supports audio shorter than 15 seconds.")

    sen_asr_s = reference_text
    sen_asr_w = runtime["whisper_model_w"].transcribe(wav, fp16=False)["text"]
    assessment = module.inference_one_seg(
        sen_asr_s,
        sen_asr_w,
        wav,
        runtime["alignment_model"],
        runtime["word_model"],
        runtime["assessment_model"],
        runtime["device"],
    )

    return {
        "wavname": upload_path.name,
        **assessment,
        "transcript_S": sen_asr_s,
        "transcript_W": sen_asr_w,
        "mode": "closed",
    }


def run_prediction(upload_path: Path, reference_text: str) -> Dict[str, Any]:
    runtime = ensure_runtime()
    with _inference_lock:
        if reference_text.strip():
            result = predict_short_closed(upload_path, reference_text.strip(), runtime)
        else:
            result = _runtime_module.predict_one_file(str(upload_path), runtime)
            result["mode"] = "open"

        result["llm_feedback"] = request_llm_feedback(
            result=result,
            reference_text=reference_text,
            filename=upload_path.name,
        )
        return result


@app.on_event("startup")
def startup_event() -> None:
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    if env_flag("MULTIPA_EAGER_LOAD", default=False):
        start_background_load()


@app.get("/", response_class=FileResponse)
def index() -> FileResponse:
    return FileResponse(FRONTEND_INDEX)


@app.get("/api/health")
def health() -> JSONResponse:
    status = runtime_status()
    if status["load_error"]:
        return JSONResponse({"status": "error", **status}, status_code=500)
    if status["loaded"]:
        return JSONResponse({"status": "ok", **status})
    return JSONResponse({"status": "not_loaded", **status})


@app.post("/api/load")
async def load_models() -> Dict[str, Any]:
    if _runtime is not None:
        return {"status": "ok", **runtime_status()}

    start_background_load()
    return {"status": "loading", **runtime_status()}


@app.post("/api/predict")
async def predict(
    file: UploadFile = File(...),
    reference_text: str = Form(default=""),
) -> Dict[str, Any]:
    filename = (file.filename or "").lower()
    if not filename.endswith(".wav"):
        raise HTTPException(status_code=400, detail="Only .wav files are supported in this minimal wrapper.")

    upload_path = save_upload(file)
    try:
        load_state = get_load_state()
        if _runtime is None and load_state["state"] == "loading":
            raise HTTPException(
                status_code=409,
                detail=f"Models are still loading. Current stage: {load_state['stage']}",
            )
        result = await run_in_threadpool(run_prediction, upload_path, reference_text)
        return {
            "status": "ok",
            "input": {
                "filename": file.filename,
                "reference_text": reference_text,
            },
            "result": result,
        }
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Inference failed: {exc}") from exc
    finally:
        try:
            upload_path.unlink(missing_ok=True)
        except OSError:
            pass
