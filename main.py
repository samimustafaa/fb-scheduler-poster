import os
import shutil
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

import requests
from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.templating import Jinja2Templates
from google import genai
from google.genai import types
from pydantic import BaseModel

load_dotenv()

app = FastAPI(title="Facebook AI Video Scheduler")
templates = Jinja2Templates(directory=str(Path(__file__).parent / "templates"))

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
DEFAULT_GEMINI_MODELS = [
    "gemini-4-neon",
    "gemini-3.8-flash",
    "gemini-3.6-flash",
    "gemini-3.5-flash-lite",
    "gemini-4-carbon",
    "gemini-2.5-flash",
]

preferred_model = os.getenv("GEMINI_MODEL", "").strip()
env_models = os.getenv("GEMINI_MODELS", "").strip()
raw_models = (
    [m.strip() for m in env_models.split(",") if m.strip()]
    if env_models
    else ([preferred_model] if preferred_model else []) + DEFAULT_GEMINI_MODELS
)
GEMINI_MODELS = list(dict.fromkeys(raw_models))

FB_PAGE_ID = os.getenv("FB_PAGE_ID", "")
FB_PAGE_ACCESS_TOKEN = os.getenv("FB_PAGE_ACCESS_TOKEN", "")
FB_GRAPH_VERSION = os.getenv("FB_GRAPH_VERSION", "v25.0")
DRY_RUN = os.getenv("DRY_RUN", "true").lower() == "true"


class CopyRequest(BaseModel):
    topic: str
    tone: str = "engaging"


class GeneratedCopy(BaseModel):
    title: str
    description: str


@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={"dry_run": DRY_RUN},
    )


@app.post("/api/generate-copy")
async def generate_copy(payload: CopyRequest):
    topic = payload.topic.strip()
    if not topic:
        raise HTTPException(status_code=400, detail="Please enter a video topic or notes first.")

    if not GEMINI_API_KEY:
        if DRY_RUN:
            return {
                "title": f"{topic[:60]} | Must-Watch Update",
                "description": (
                    f"Here is a quick look at {topic}. "
                    "Drop your thoughts in the comments below! #Video #Update"
                ),
                "dry_run": True,
            }
        raise HTTPException(status_code=500, detail="GEMINI_API_KEY is not configured in .env.")

    client = genai.Client(api_key=GEMINI_API_KEY)
    prompt = (
        f"Write a compelling Facebook Page video title (max 80 characters) and "
        f"description (2-3 short sentences + 3 relevant hashtags) in a {payload.tone} tone.\n\n"
        f"Video topic/notes: {topic}"
    )

    errors = []
    for model_name in GEMINI_MODELS:
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=GeneratedCopy,
                    temperature=0.7,
                ),
            )
            parsed = GeneratedCopy.model_validate_json(response.text)
            return {
                "title": parsed.title,
                "description": parsed.description,
                "model_used": model_name,
                "dry_run": False,
            }
        except Exception as exc:
            errors.append(f"{model_name}: {exc}")
            continue

    raise HTTPException(
        status_code=502,
        detail=f"All Gemini models failed: {' | '.join(errors)}",
    )


@app.post("/api/schedule-video")
async def schedule_video(
    video: UploadFile = File(...),
    title: str = Form(...),
    description: str = Form(""),
    scheduled_time: str = Form(...),
):
    if not video.filename:
        raise HTTPException(status_code=400, detail="Please select a video file.")

    try:
        dt = datetime.fromisoformat(scheduled_time)
        if dt.tzinfo is None:
            dt = dt.astimezone()
        dt_utc = dt.astimezone(timezone.utc)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="Invalid date/time format.") from exc

    now_utc = datetime.now(timezone.utc)
    if dt_utc < now_utc + timedelta(minutes=10):
        raise HTTPException(
            status_code=400,
            detail="Facebook requires scheduled_publish_time to be at least 10 minutes in the future.",
        )

    scheduled_ts = int(dt_utc.timestamp())

    if DRY_RUN or not (FB_PAGE_ID and FB_PAGE_ACCESS_TOKEN):
        if not DRY_RUN:
            raise HTTPException(
                status_code=500,
                detail="FB_PAGE_ID and FB_PAGE_ACCESS_TOKEN must be set in .env (or enable DRY_RUN=true).",
            )
        return JSONResponse(
            {
                "status": "scheduled_dry_run",
                "video_id": "dry_run_1234567890",
                "title": title,
                "scheduled_unix": scheduled_ts,
                "scheduled_utc": dt_utc.isoformat(),
                "message": "Dry-run mode active: validated inputs without calling Meta Graph API.",
            }
        )

    suffix = Path(video.filename).suffix or ".mp4"
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            shutil.copyfileobj(video.file, tmp)
            tmp_path = tmp.name

        url = f"https://graph-video.facebook.com/{FB_GRAPH_VERSION}/{FB_PAGE_ID}/videos"
        with open(tmp_path, "rb") as f:
            fb_res = requests.post(
                url,
                data={
                    "title": title,
                    "description": description,
                    "published": "false",
                    "scheduled_publish_time": scheduled_ts,
                    "access_token": FB_PAGE_ACCESS_TOKEN,
                },
                files={"source": (video.filename, f, video.content_type or "video/mp4")},
                timeout=300,
            )

        if not fb_res.ok:
            raise HTTPException(
                status_code=fb_res.status_code,
                detail=f"Meta Graph API error: {fb_res.text}",
            )

        data = fb_res.json()
        return {
            "status": "scheduled",
            "video_id": data.get("id"),
            "title": title,
            "scheduled_unix": scheduled_ts,
            "scheduled_utc": dt_utc.isoformat(),
        }
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)