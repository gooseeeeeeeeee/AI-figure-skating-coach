from __future__ import annotations

import os
import shutil
import tempfile
from typing import Any, Dict

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware

# 确保可以导入 inference_api（位于项目根目录下的 CCF_BDCI_Competition）
BACKEND_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(BACKEND_DIR, os.pardir))
REPO_ROOT = os.path.join(PROJECT_ROOT, "CCF_BDCI_Competition")
if os.path.isdir(REPO_ROOT) and REPO_ROOT not in os.sys.path:
    os.sys.path.insert(0, REPO_ROOT)

try:
    from inference_api import analyze_video
except Exception as exc:  # pragma: no cover
    analyze_video = None  # type: ignore
    _analyze_import_error = exc
else:
    _analyze_import_error = None


app = FastAPI()

# CORS: 开发阶段允许所有来源
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
async def health() -> Dict[str, str]:
    """健康检查端点。"""
    return {"status": "ok"}


@app.post("/analyze")
async def analyze(file: UploadFile = File(...)) -> Dict[str, Any]:
    """接收视频文件，保存到临时文件，调用 analyze_video，然后删除临时文件。"""
    if analyze_video is None:
        raise HTTPException(status_code=500, detail=f"inference_api 导入失败: {_analyze_import_error}")

    suffix = os.path.splitext(file.filename or "video.mp4")[1] or ".mp4"
    tmp_path = None

    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp_path = tmp.name
            await _copy_upload_to_tmp(file, tmp)

        # 调用已有的分析函数
        result = analyze_video(tmp_path)
        # result 应该已经是期望格式的 dict
        return result
    except HTTPException:
        # 已经是 HTTPException，直接抛出
        raise
    except Exception as exc:  # 统一转成 500
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    finally:
        try:
            await file.close()
        except Exception:
            pass
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass


async def _copy_upload_to_tmp(src: UploadFile, dst) -> None:
    """异步读取 UploadFile 并写入到临时文件对象。"""
    # UploadFile.file 是一个 SpooledTemporaryFile，同步写即可
    src.file.seek(0)
    shutil.copyfileobj(src.file, dst)
