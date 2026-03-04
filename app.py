from __future__ import annotations

import asyncio
import os
import shutil
import tempfile
from typing import Any, Dict

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

from dotenv import load_dotenv

# 项目根目录
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
UPLOAD_DIR = os.path.join(PROJECT_ROOT, "uploads")
AUDIO_DIR = os.path.join(PROJECT_ROOT, "audio")
STATIC_DIR = os.path.join(PROJECT_ROOT, "static")

os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(AUDIO_DIR, exist_ok=True)
os.makedirs(STATIC_DIR, exist_ok=True)

# 确保可以导入 CCF_BDCI_Competition 中的 inference_api
CCF_REPO_ROOT = os.path.join(PROJECT_ROOT, "CCF_BDCI_Competition")
if os.path.isdir(CCF_REPO_ROOT) and CCF_REPO_ROOT not in os.sys.path:
    os.sys.path.insert(0, CCF_REPO_ROOT)

from inference_api import analyze_video  # type: ignore
from llm_utils import generate_coaching_advice
from tts_utils import text_to_speech

load_dotenv()

ANALYZE_TIMEOUT = 60  # 秒
MAX_UPLOAD_SIZE = 500 * 1024 * 1024  # 500MB

app = FastAPI()

# CORS（方便前端本地调试）
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 静态文件（前端页面会放在 static/index.html）
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/", response_class=HTMLResponse)
async def index() -> Any:
    """返回前端页面 static/index.html。"""
    index_path = os.path.join(STATIC_DIR, "index.html")
    if not os.path.isfile(index_path):
        # 还没写前端时的占位提示
        return HTMLResponse("<h1>Jump Pose Analysis</h1><p>Frontend not ready yet.</p>")
    return FileResponse(index_path)


@app.post("/analyze")
async def analyze(file: UploadFile = File(...)) -> Dict[str, Any]:
    """上传视频 -> 调用骨骼模型 + LLM + TTS，返回 JSON 结果。"""
    # 基于 Content-Length 做简单大小限制（如果有的话）
    content_length = file.headers.get("content-length") or file.headers.get("Content-Length")
    if content_length is not None:
        try:
            if int(content_length) > MAX_UPLOAD_SIZE:
                raise HTTPException(status_code=413, detail="File too large; max 500MB.")
        except ValueError:
            pass

    # 保存到 uploads 目录
    suffix = os.path.splitext(file.filename or "video.mp4")[1] or ".mp4"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix, dir=UPLOAD_DIR) as tmp:
        temp_video_path = tmp.name
        await _copy_upload_to_tmp(file, tmp)

    # 再次检查实际大小
    try:
        size = os.path.getsize(temp_video_path)
        if size > MAX_UPLOAD_SIZE:
            os.remove(temp_video_path)
            raise HTTPException(status_code=413, detail="File too large; max 500MB.")
    except FileNotFoundError:
        raise HTTPException(status_code=400, detail="Failed to save upload; please try again.")

    try:
        # 1. 调用骨骼动作识别模型（放到线程池并设置超时）
        analysis_result = await asyncio.wait_for(
            run_in_threadpool(analyze_video, temp_video_path), timeout=ANALYZE_TIMEOUT
        )

        # 2. 调用 LLM 生成结构化教练建议
        advice_dict = await asyncio.wait_for(
            run_in_threadpool(generate_coaching_advice, analysis_result), timeout=ANALYZE_TIMEOUT
        )

        # 3. 生成语音文件（朗读 summary + detail_advice + action_task）
        audio_filename = os.path.splitext(os.path.basename(temp_video_path))[0] + ".mp3"
        audio_path = os.path.join(AUDIO_DIR, audio_filename)
        tts_text = (
            f"{advice_dict.get('summary', '')}. "
            f"{advice_dict.get('detail_advice', '')}. "
            f"Next training task: {advice_dict.get('action_task', '')}"
        )
        await asyncio.wait_for(
            run_in_threadpool(text_to_speech, tts_text, audio_path), timeout=ANALYZE_TIMEOUT
        )

        audio_url = f"/audio/{audio_filename}"

        # 4. 组合返回结果
        response_data: Dict[str, Any] = {
            "action_label": analysis_result.get("action_label"),
            "action_id": analysis_result.get("action_id"),
            "score": analysis_result.get("score"),
            "features": analysis_result.get("features"),
            "advice": advice_dict,
            "audio_url": audio_url,
        }
        return response_data
    except asyncio.TimeoutError:
        raise HTTPException(status_code=504, detail="Analysis timed out; try a shorter video.")
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))
    finally:
        # 删除临时视频文件
        try:
            os.remove(temp_video_path)
        except Exception:
            pass
        try:
            await file.close()
        except Exception:
            pass


@app.get("/audio/{filename}")
async def get_audio(filename: str) -> Any:
    """提供生成好的音频文件。"""
    safe_name = os.path.basename(filename)
    audio_path = os.path.join(AUDIO_DIR, safe_name)
    if not os.path.isfile(audio_path):
        raise HTTPException(status_code=404, detail="Audio file not found.")
    return FileResponse(audio_path, media_type="audio/mpeg")


async def _copy_upload_to_tmp(src: UploadFile, dst) -> None:
    """异步读取 UploadFile 并写入到目标文件对象。"""
    src.file.seek(0)
    await run_in_threadpool(shutil.copyfileobj, src.file, dst)
