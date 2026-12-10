import os
import shutil
import sqlite3
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

import requests
from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from google import genai
from google.genai import types
from pydantic import BaseModel

try:
    import psycopg2
    from psycopg2.extras import RealDictCursor
except ImportError:
    psycopg2 = None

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
DATABASE_URL = os.getenv("DATABASE_URL", "").strip()
IS_VERCEL = bool(os.getenv("VERCEL"))
SQLITE_PATH = "/tmp/videos.db" if IS_VERCEL else str(Path(__file__).parent / "videos.db")


def get_db():
    if DATABASE_URL and psycopg2 is not None:
        conn = psycopg2.connect(DATABASE_URL, cursor_factory=RealDictCursor)
        return conn, "postgres"
    conn = sqlite3.connect(SQLITE_PATH)
    conn.row_factory = sqlite3.Row
    return conn, "sqlite"


def init_db():
    conn, kind = get_db()
    try:
        cur = conn.cursor()
        if kind == "postgres":
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS videos (
                    id SERIAL PRIMARY KEY,
                    fb_video_id TEXT NOT NULL,
                    title TEXT NOT NULL,
                    description TEXT NOT NULL DEFAULT '',
                    filename TEXT NOT NULL DEFAULT '',
                    scheduled_ts BIGINT NOT NULL,
                    scheduled_utc TEXT NOT NULL,
                    created_utc TEXT NOT NULL
                )
                """
            )
        else:
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS videos (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    fb_video_id TEXT NOT NULL,
                    title TEXT NOT NULL,
                    description TEXT NOT NULL DEFAULT '',
                    filename TEXT NOT NULL DEFAULT '',
                    scheduled_ts INTEGER NOT NULL,
                    scheduled_utc TEXT NOT NULL,
                    created_utc TEXT NOT NULL
                )
                """
            )
        conn.commit()
    finally:
        conn.close()


init_db()


class CopyRequest(BaseModel):
    topic: str
    tone: str = "engaging"


class GeneratedCopy(BaseModel):
    title: str
    description: str


class VideoUpdateRequest(BaseModel):
    title: str
    description: str = ""
    scheduled_time: str


@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={"using_ephemeral_db": IS_VERCEL and not DATABASE_URL},
    )


@app.get("/videos", response_class=HTMLResponse)
async def scheduled_videos_page(request: Request):
    now_ts = int(datetime.now(timezone.utc).timestamp())
    conn, kind = get_db()
    try:
        cur = conn.cursor()
        placeholder = "%s" if kind == "postgres" else "?"
        cur.execute(
            f"SELECT * FROM videos WHERE scheduled_ts > {placeholder} ORDER BY scheduled_ts ASC",
            (now_ts,),
        )
        rows = [dict(r) for r in cur.fetchall()]
    finally:
        conn.close()

    return templates.TemplateResponse(
        request=request,
        name="videos.html",
        context={
            "videos": rows,
            "using_ephemeral_db": IS_VERCEL and not DATABASE_URL,
        },
    )


@app.get("/posted", response_class=HTMLResponse)
async def posted_videos_page(request: Request):
    now_ts = int(datetime.now(timezone.utc).timestamp())
    cutoff_ts = now_ts - (15 * 24 * 60 * 60)  # 15 days ago
    conn, kind = get_db()
    try:
        cur = conn.cursor()
        placeholder = "%s" if kind == "postgres" else "?"
        cur.execute(f"DELETE FROM videos WHERE scheduled_ts <= {placeholder}", (cutoff_ts,))
        conn.commit()
        cur.execute(
            f"SELECT * FROM videos WHERE scheduled_ts <= {placeholder} ORDER BY scheduled_ts DESC",
            (now_ts,),
        )
        rows = [dict(r) for r in cur.fetchall()]
    finally:
        conn.close()

    return templates.TemplateResponse(
        request=request,
        name="posted.html",
        context={
            "videos": rows,
            "fb_page_id": FB_PAGE_ID,
            "using_ephemeral_db": IS_VERCEL and not DATABASE_URL,
        },
    )

@app.post("/api/generate-copy")
async def generate_copy(payload: CopyRequest):
    topic = payload.topic.strip()
    if not topic:
        raise HTTPException(status_code=400, detail="Please enter a video topic or notes first.")

    if not GEMINI_API_KEY:
        raise HTTPException(status_code=500, detail="GEMINI_API_KEY is not configured.")

    client = genai.Client(api_key=GEMINI_API_KEY)
    prompt = (
        "Ju jeni një ekspert i marketingut në rrjetet sociale. "
        "Shkruani VETËM NË GJUHËN SHQIPE (Albanian ONLY) një titull tërheqës për video në Facebook Page "
        "(maksimumi 80 karaktere) dhe një përshkrim (2-3 fjali të shkurtra + 3 hashtags përkatës në shqip) "
        f"me ton {payload.tone}. Pavarësisht gjuhës së shënimeve më poshtë, "
        "titulli, përshkrimi dhe hashtags DUHET të jenë 100% në shqip.\n\n"
        f"Tema ose shënimet e videos: {topic}"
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

    if not (FB_PAGE_ID and FB_PAGE_ACCESS_TOKEN):
        raise HTTPException(
            status_code=500,
            detail="FB_PAGE_ID and FB_PAGE_ACCESS_TOKEN must be configured.",
        )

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
        fb_video_id = str(data.get("id", ""))
        created_utc = now_utc.isoformat()

        conn, kind = get_db()
        try:
            cur = conn.cursor()
            p = "%s" if kind == "postgres" else "?"
            cur.execute(
                f"""
                INSERT INTO videos (fb_video_id, title, description, filename, scheduled_ts, scheduled_utc, created_utc)
                VALUES ({p}, {p}, {p}, {p}, {p}, {p}, {p})
                """,
                (
                    fb_video_id,
                    title,
                    description,
                    video.filename,
                    scheduled_ts,
                    dt_utc.isoformat(),
                    created_utc,
                ),
            )
            conn.commit()
        finally:
            conn.close()

        return {
            "status": "scheduled",
            "video_id": fb_video_id,
            "title": title,
            "scheduled_unix": scheduled_ts,
            "scheduled_utc": dt_utc.isoformat(),
        }
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)


@app.put("/api/videos/{video_id}")
async def update_scheduled_video(video_id: int, payload: VideoUpdateRequest):
    conn, kind = get_db()
    try:
        cur = conn.cursor()
        p = "%s" if kind == "postgres" else "?"
        cur.execute(f"SELECT * FROM videos WHERE id = {p}", (video_id,))
        row = cur.fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Video not found.")
        video_row = dict(row)

        now_utc = datetime.now(timezone.utc)
        if video_row["scheduled_ts"] <= int(now_utc.timestamp()):
            raise HTTPException(status_code=400, detail="Posted videos cannot be edited.")

        try:
            dt = datetime.fromisoformat(payload.scheduled_time)
            if dt.tzinfo is None:
                dt = dt.astimezone()
            dt_utc = dt.astimezone(timezone.utc)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail="Invalid date/time format.") from exc

        if dt_utc < now_utc + timedelta(minutes=10):
            raise HTTPException(
                status_code=400,
                detail="Scheduled time must be at least 10 minutes in the future.",
            )

        new_ts = int(dt_utc.timestamp())
        fb_note = ""
        if FB_PAGE_ACCESS_TOKEN and video_row["fb_video_id"]:
            fb_url = f"https://graph.facebook.com/{FB_GRAPH_VERSION}/{video_row['fb_video_id']}"
            fb_res = requests.post(
                fb_url,
                data={
                    "title": payload.title,
                    "description": payload.description,
                    "scheduled_publish_time": new_ts,
                    "access_token": FB_PAGE_ACCESS_TOKEN,
                },
                timeout=30,
            )
            if not fb_res.ok:
                fb_note = f" (Saved locally; Meta Graph API returned: {fb_res.text})"

        cur.execute(
            f"""
            UPDATE videos
            SET title = {p}, description = {p}, scheduled_ts = {p}, scheduled_utc = {p}
            WHERE id = {p}
            """,
            (payload.title, payload.description, new_ts, dt_utc.isoformat(), video_id),
        )
        conn.commit()
        return {"status": "updated", "message": f"Updated successfully{fb_note}"}
    finally:
        conn.close()


@app.delete("/api/videos/{video_id}")
async def delete_scheduled_video(video_id: int):
    conn, kind = get_db()
    try:
        cur = conn.cursor()
        p = "%s" if kind == "postgres" else "?"
        cur.execute(f"SELECT * FROM videos WHERE id = {p}", (video_id,))
        row = cur.fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Video not found.")
        video_row = dict(row)

        now_ts = int(datetime.now(timezone.utc).timestamp())
        if video_row["scheduled_ts"] <= now_ts:
            raise HTTPException(status_code=400, detail="Posted videos cannot be deleted here.")

        fb_note = ""
        if FB_PAGE_ACCESS_TOKEN and video_row["fb_video_id"]:
            fb_url = f"https://graph.facebook.com/{FB_GRAPH_VERSION}/{video_row['fb_video_id']}"
            fb_res = requests.delete(
                fb_url,
                params={"access_token": FB_PAGE_ACCESS_TOKEN},
                timeout=30,
            )
            if not fb_res.ok:
                fb_note = " (Removed from queue; if it still appears in Meta Business Suite, cancel it there too.)"

        cur.execute(f"DELETE FROM videos WHERE id = {p}", (video_id,))
        conn.commit()
        return {"status": "deleted", "message": f"Deleted from scheduled queue{fb_note}"}
    finally:
        conn.close()