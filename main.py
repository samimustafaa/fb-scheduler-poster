import json
import os
import sqlite3
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import List, Optional

import boto3
import requests
from botocore.config import Config
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.templating import Jinja2Templates
from google import genai
from google.genai import types
from pydantic import BaseModel

try:
    import psycopg2
    from psycopg2 import pool as pg_pool
    from psycopg2.extras import RealDictCursor
except ImportError:
    psycopg2 = None
    pg_pool = None

load_dotenv()

app = FastAPI(title="Pendimi ne Islam — Video Scheduler")
templates = Jinja2Templates(directory=str(Path(__file__).parent / "templates"))

ALLOWED_IPS = {ip.strip() for ip in os.getenv("ALLOWED_IPS", "").split(",") if ip.strip()}


@app.middleware("http")
async def ip_allowlist_middleware(request: Request, call_next):
    if ALLOWED_IPS and request.method in {"POST", "PUT", "DELETE"}:
        forwarded = request.headers.get("x-forwarded-for", "")
        client_ip = forwarded.split(",")[0].strip() if forwarded else (request.client.host if request.client else "")
        if client_ip not in ALLOWED_IPS:
            return JSONResponse(status_code=403, content={"detail": "Nuk ke leje nga kjo pajisje (IP e paautorizuar)."})
    return await call_next(request)


GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
DEFAULT_GEMINI_MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-3.8-flash",
    "gemini-3.6-flash",
    "gemini-4-neon",
    "gemini-4-carbon",
]
preferred_model = os.getenv("GEMINI_MODEL", "").strip()
env_models = os.getenv("GEMINI_MODELS", "").strip()
raw_models = (
    [m.strip() for m in env_models.split(",") if m.strip()]
    if env_models
    else ([preferred_model] if preferred_model else []) + DEFAULT_GEMINI_MODELS
)
GEMINI_MODELS = list(dict.fromkeys(raw_models))
_WORKING_MODEL = None

FB_PAGE_ID = os.getenv("FB_PAGE_ID", "")
FB_PAGE_ACCESS_TOKEN = os.getenv("FB_PAGE_ACCESS_TOKEN", "")
FB_GRAPH_VERSION = os.getenv("FB_GRAPH_VERSION", "v25.0")

R2_ACCOUNT_ID = os.getenv("R2_ACCOUNT_ID", "").strip()
R2_ACCESS_KEY_ID = os.getenv("R2_ACCESS_KEY_ID", "").strip()
R2_SECRET_ACCESS_KEY = os.getenv("R2_SECRET_ACCESS_KEY", "").strip()
R2_BUCKET_NAME = os.getenv("R2_BUCKET_NAME", "").strip()

DATABASE_URL = os.getenv("DATABASE_URL", "").strip()
IS_VERCEL = bool(os.getenv("VERCEL"))
SQLITE_PATH = "/tmp/videos.db" if IS_VERCEL else str(Path(__file__).parent / "videos.db")

_PG_POOL = None


def _get_pg_pool():
    global _PG_POOL
    if _PG_POOL is None and DATABASE_URL and pg_pool is not None:
        _PG_POOL = pg_pool.SimpleConnectionPool(
            1, 5, DATABASE_URL, cursor_factory=RealDictCursor
        )
    return _PG_POOL


def get_db():
    pool_obj = _get_pg_pool()
    if pool_obj is not None:
        try:
            conn = pool_obj.getconn()
            if conn.closed:
                pool_obj.putconn(conn, close=True)
                conn = pool_obj.getconn()
            return conn, "postgres"
        except Exception:
            conn = psycopg2.connect(DATABASE_URL, cursor_factory=RealDictCursor)
            return conn, "postgres"
    conn = sqlite3.connect(SQLITE_PATH)
    conn.row_factory = sqlite3.Row
    return conn, "sqlite"


def release_db(conn, kind: str):
    pool_obj = _get_pg_pool()
    if kind == "postgres" and pool_obj is not None:
        try:
            pool_obj.putconn(conn)
            return
        except Exception:
            pass
    try:
        conn.close()
    except Exception:
        pass


def get_counts(cur, kind: str, now_ts: int):
    p = "%s" if kind == "postgres" else "?"
    cur.execute(
        f"""
        SELECT
            COALESCE(SUM(CASE WHEN scheduled_ts > {p} THEN 1 ELSE 0 END), 0) AS sched_cnt,
            COALESCE(SUM(CASE WHEN scheduled_ts <= {p} THEN 1 ELSE 0 END), 0) AS post_cnt
        FROM videos
        """,
        (now_ts, now_ts),
    )
    row = cur.fetchone()
    sched_cnt = row["sched_cnt"] if isinstance(row, dict) else row[0]
    post_cnt = row["post_cnt"] if isinstance(row, dict) else row[1]
    return int(sched_cnt), int(post_cnt)


def get_all_groups(cur):
    cur.execute("SELECT id, name, url, created_utc FROM fb_groups ORDER BY id ASC")
    return [dict(r) for r in cur.fetchall()]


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
                    object_key TEXT NOT NULL DEFAULT '',
                    thumbnail TEXT NOT NULL DEFAULT '',
                    target_groups TEXT NOT NULL DEFAULT '[]',
                    shared_groups TEXT NOT NULL DEFAULT '[]',
                    group_statuses TEXT NOT NULL DEFAULT '{}',
                    scheduled_ts BIGINT NOT NULL,
                    scheduled_utc TEXT NOT NULL,
                    created_utc TEXT NOT NULL
                )
                """
            )
            cur.execute("ALTER TABLE videos ADD COLUMN IF NOT EXISTS object_key TEXT NOT NULL DEFAULT ''")
            cur.execute("ALTER TABLE videos ADD COLUMN IF NOT EXISTS thumbnail TEXT NOT NULL DEFAULT ''")
            cur.execute("ALTER TABLE videos ADD COLUMN IF NOT EXISTS target_groups TEXT NOT NULL DEFAULT '[]'")
            cur.execute("ALTER TABLE videos ADD COLUMN IF NOT EXISTS shared_groups TEXT NOT NULL DEFAULT '[]'")
            cur.execute("ALTER TABLE videos ADD COLUMN IF NOT EXISTS group_statuses TEXT NOT NULL DEFAULT '{}'")
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS fb_groups (
                    id SERIAL PRIMARY KEY,
                    name TEXT NOT NULL,
                    url TEXT NOT NULL,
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
                    object_key TEXT NOT NULL DEFAULT '',
                    thumbnail TEXT NOT NULL DEFAULT '',
                    target_groups TEXT NOT NULL DEFAULT '[]',
                    shared_groups TEXT NOT NULL DEFAULT '[]',
                    group_statuses TEXT NOT NULL DEFAULT '{}',
                    scheduled_ts INTEGER NOT NULL,
                    scheduled_utc TEXT NOT NULL,
                    created_utc TEXT NOT NULL
                )
                """
            )
            for col_sql in [
                "ALTER TABLE videos ADD COLUMN object_key TEXT NOT NULL DEFAULT ''",
                "ALTER TABLE videos ADD COLUMN thumbnail TEXT NOT NULL DEFAULT ''",
                "ALTER TABLE videos ADD COLUMN target_groups TEXT NOT NULL DEFAULT '[]'",
                "ALTER TABLE videos ADD COLUMN shared_groups TEXT NOT NULL DEFAULT '[]'",
                "ALTER TABLE videos ADD COLUMN group_statuses TEXT NOT NULL DEFAULT '{}'",
            ]:
                try:
                    cur.execute(col_sql)
                except sqlite3.OperationalError:
                    pass
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS fb_groups (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT NOT NULL,
                    url TEXT NOT NULL,
                    created_utc TEXT NOT NULL
                )
                """
            )
        conn.commit()
    finally:
        release_db(conn, kind)


init_db()


def get_r2_client():
    if not all([R2_ACCOUNT_ID, R2_ACCESS_KEY_ID, R2_SECRET_ACCESS_KEY, R2_BUCKET_NAME]):
        raise HTTPException(
            status_code=500,
            detail="Cloudflare R2 is not configured. Add R2_ACCOUNT_ID, R2_ACCESS_KEY_ID, R2_SECRET_ACCESS_KEY, and R2_BUCKET_NAME in Vercel.",
        )
    return boto3.client(
        "s3",
        endpoint_url=f"https://{R2_ACCOUNT_ID}.r2.cloudflarestorage.com",
        aws_access_key_id=R2_ACCESS_KEY_ID,
        aws_secret_access_key=R2_SECRET_ACCESS_KEY,
        config=Config(signature_version="s3v4"),
        region_name="auto",
    )


def enrich_videos(rows):
    s3 = None
    r2_ok = all([R2_ACCOUNT_ID, R2_ACCESS_KEY_ID, R2_SECRET_ACCESS_KEY, R2_BUCKET_NAME])

    result = []
    for r in rows:
        item = dict(r)
        try:
            item["selected_group_ids"] = json.loads(item.get("target_groups") or "[]")
        except Exception:
            item["selected_group_ids"] = []
        try:
            item["shared_group_ids"] = json.loads(item.get("shared_groups") or "[]")
        except Exception:
            item["shared_group_ids"] = []
        try:
            parsed_gs = json.loads(item.get("group_statuses") or "{}")
            item["group_statuses"] = parsed_gs if isinstance(parsed_gs, dict) else {}
        except Exception:
            item["group_statuses"] = {}

        if not item.get("thumbnail") and FB_PAGE_ACCESS_TOKEN and item.get("fb_video_id"):
            try:
                fb_res = requests.get(
                    f"https://graph.facebook.com/{FB_GRAPH_VERSION}/{item['fb_video_id']}",
                    params={"fields": "picture", "access_token": FB_PAGE_ACCESS_TOKEN},
                    timeout=3,
                )
                if fb_res.ok:
                    item["thumbnail"] = fb_res.json().get("picture", "")
            except Exception:
                pass

        item["video_url"] = ""
        if not item.get("thumbnail") and r2_ok and item.get("object_key"):
            if s3 is None:
                s3 = get_r2_client()
            try:
                item["video_url"] = s3.generate_presigned_url(
                    "get_object",
                    Params={"Bucket": R2_BUCKET_NAME, "Key": item["object_key"]},
                    ExpiresIn=3600,
                )
            except Exception:
                item["video_url"] = ""
        result.append(item)
    return result


class CopyRequest(BaseModel):
    topic: str
    tone: str = "engaging"


class GeneratedCopy(BaseModel):
    title: str
    description: str


class PresignRequest(BaseModel):
    filename: str
    content_type: str = "video/mp4"


class ScheduleRequest(BaseModel):
    object_key: str
    filename: str
    title: str
    description: str = ""
    scheduled_time: str
    thumbnail: str = ""
    group_ids: List[int] = []


class VideoUpdateRequest(BaseModel):
    title: str
    description: str = ""
    scheduled_time: str


class GroupIdsRequest(BaseModel):
    group_ids: List[int] = []
    target_groups: List[int] = []


class MarkSharedRequest(BaseModel):
    group_id: Optional[int] = None
    group_ids: List[int] = []
    status: str = "approved"


class GroupRequest(BaseModel):
    name: str
    url: str


class BulkGroupRequest(BaseModel):
    lines: str


@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    now_ts = int(datetime.now(timezone.utc).timestamp())
    conn, kind = get_db()
    try:
        cur = conn.cursor()
        sched_cnt, post_cnt = get_counts(cur, kind, now_ts)
        groups = get_all_groups(cur)
    finally:
        release_db(conn, kind)

    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={
            "scheduled_count": sched_cnt,
            "posted_count": post_cnt,
            "groups": groups,
            "r2_ready": all([R2_ACCOUNT_ID, R2_ACCESS_KEY_ID, R2_SECRET_ACCESS_KEY, R2_BUCKET_NAME]),
        },
        headers={"Cache-Control": "no-store"},
    )


@app.get("/videos", response_class=HTMLResponse)
async def scheduled_videos_page(request: Request):
    now_ts = int(datetime.now(timezone.utc).timestamp())
    conn, kind = get_db()
    try:
        cur = conn.cursor()
        p = "%s" if kind == "postgres" else "?"
        cur.execute(
            f"SELECT * FROM videos WHERE scheduled_ts > {p} ORDER BY scheduled_ts ASC",
            (now_ts,),
        )
        rows = enrich_videos(cur.fetchall())
        groups = get_all_groups(cur)
        sched_cnt, post_cnt = get_counts(cur, kind, now_ts)
    finally:
        release_db(conn, kind)

    return templates.TemplateResponse(
        request=request,
        name="videos.html",
        context={
            "videos": rows,
            "groups": groups,
            "scheduled_count": sched_cnt,
            "posted_count": post_cnt,
        },
        headers={"Cache-Control": "no-store"},
    )


@app.get("/posted", response_class=HTMLResponse)
async def posted_videos_page(request: Request):
    now_ts = int(datetime.now(timezone.utc).timestamp())
    cutoff_ts = now_ts - (15 * 24 * 60 * 60)
    conn, kind = get_db()
    try:
        cur = conn.cursor()
        p = "%s" if kind == "postgres" else "?"
        cur.execute(f"DELETE FROM videos WHERE scheduled_ts <= {p}", (cutoff_ts,))
        conn.commit()
        cur.execute(
            f"SELECT * FROM videos WHERE scheduled_ts <= {p} ORDER BY scheduled_ts DESC",
            (now_ts,),
        )
        rows = enrich_videos(cur.fetchall())
        groups = get_all_groups(cur)
        sched_cnt, post_cnt = get_counts(cur, kind, now_ts)
    finally:
        release_db(conn, kind)

    return templates.TemplateResponse(
        request=request,
        name="posted.html",
        context={
            "videos": rows,
            "groups": groups,
            "fb_page_id": FB_PAGE_ID,
            "scheduled_count": sched_cnt,
            "posted_count": post_cnt,
        },
        headers={"Cache-Control": "no-store"},
    )


@app.get("/groups", response_class=HTMLResponse)
async def groups_page(request: Request):
    now_ts = int(datetime.now(timezone.utc).timestamp())
    conn, kind = get_db()
    try:
        cur = conn.cursor()
        groups = get_all_groups(cur)
        sched_cnt, post_cnt = get_counts(cur, kind, now_ts)
    finally:
        release_db(conn, kind)

    return templates.TemplateResponse(
        request=request,
        name="groups.html",
        context={
            "groups": groups,
            "scheduled_count": sched_cnt,
            "posted_count": post_cnt,
        },
        headers={"Cache-Control": "no-store"},
    )


@app.post("/api/groups")
async def add_group(payload: GroupRequest):
    name = payload.name.strip()
    url = payload.url.strip()
    if not name or not url:
        raise HTTPException(status_code=400, detail="Shkruaj emrin dhe linkun e grupit.")
    if "facebook.com" not in url.lower():
        raise HTTPException(status_code=400, detail="Linku duhet të jetë një grup i vlefshëm në facebook.com.")

    now_utc = datetime.now(timezone.utc).isoformat()
    conn, kind = get_db()
    try:
        cur = conn.cursor()
        p = "%s" if kind == "postgres" else "?"
        cur.execute(
            f"INSERT INTO fb_groups (name, url, created_utc) VALUES ({p}, {p}, {p})",
            (name, url, now_utc),
        )
        conn.commit()
    finally:
        release_db(conn, kind)

    return {"status": "created", "name": name}


@app.delete("/api/groups/{group_id}")
async def delete_group(group_id: int):
    conn, kind = get_db()
    try:
        cur = conn.cursor()
        p = "%s" if kind == "postgres" else "?"
        cur.execute(f"DELETE FROM fb_groups WHERE id = {p}", (group_id,))
        conn.commit()
    finally:
        release_db(conn, kind)

    return {"status": "deleted"}


@app.post("/api/groups/bulk")
async def bulk_add_groups(payload: BulkGroupRequest):
    raw_lines = [line.strip() for line in payload.lines.splitlines() if line.strip()]
    if not raw_lines:
        raise HTTPException(status_code=400, detail="Ngjit të paktën një link grupi.")

    now_utc = datetime.now(timezone.utc).isoformat()
    conn, kind = get_db()
    added = 0
    try:
        cur = conn.cursor()
        p = "%s" if kind == "postgres" else "?"
        cur.execute("SELECT url FROM fb_groups")
        existing_urls = {
            (r["url"] if isinstance(r, dict) else r[0]).strip().rstrip("/")
            for r in cur.fetchall()
        }

        for line in raw_lines:
            if "|" in line:
                parts = line.split("|", 1)
                name, url = parts[0].strip(), parts[1].strip()
            else:
                url = line.strip()
                slug = url.rstrip("/").split("/")[-1].split("?")[0]
                name = slug.replace("-", " ").replace("_", " ").title() if slug and not slug.isdigit() else f"Grup {slug}"

            if "facebook.com" not in url.lower():
                continue
            clean_url = url.rstrip("/")
            if clean_url in existing_urls:
                continue

            cur.execute(
                f"INSERT INTO fb_groups (name, url, created_utc) VALUES ({p}, {p}, {p})",
                (name or "Facebook Group", url, now_utc),
            )
            existing_urls.add(clean_url)
            added += 1

        conn.commit()
    finally:
        release_db(conn, kind)

    if added == 0:
        raise HTTPException(status_code=400, detail="Nuk u shtua asnjë grup i ri (kontrollo linqet e facebook.com).")
    return {"status": "created", "added": added}


@app.post("/api/generate-copy")
async def generate_copy(payload: CopyRequest):
    global _WORKING_MODEL

    topic = payload.topic.strip()
    if not topic:
        raise HTTPException(status_code=400, detail="Shkruaj temën ose shënimet e videos së pari.")
    if not GEMINI_API_KEY:
        raise HTTPException(status_code=500, detail="GEMINI_API_KEY is not configured.")

    client = genai.Client(
        api_key=GEMINI_API_KEY,
        http_options=types.HttpOptions(timeout=10_000),
    )
    prompt = (
        "Ju jeni një ekspert i marketingut në rrjetet sociale. "
        "Shkruani VETËM NË GJUHËN SHQIPE (Albanian ONLY) një titull tërheqës për video në Facebook Page "
        "(maksimumi 80 karaktere) dhe një përshkrim (2-3 fjali të shkurtra + 3 hashtags përkatës në shqip) "
        f"me ton {payload.tone}. Pavarësisht gjuhës së shënimeve më poshtë, "
        "titulli, përshkrimi dhe hashtags DUHET të jenë 100% në shqip.\n\n"
        f"Tema ose shënimet e videos: {topic}"
    )

    models_to_try = (
        [_WORKING_MODEL] + [m for m in GEMINI_MODELS if m != _WORKING_MODEL]
        if _WORKING_MODEL
        else GEMINI_MODELS
    )

    errors = []
    for model_name in models_to_try:
        try:
            config_kwargs = {
                "response_mime_type": "application/json",
                "response_schema": GeneratedCopy,
                "temperature": 0.7,
            }
            if "2.5" in model_name:
                config_kwargs["thinking_config"] = types.ThinkingConfig(thinking_budget=0)

            response = client.models.generate_content(
                model=model_name,
                contents=prompt,
                config=types.GenerateContentConfig(**config_kwargs),
            )
            parsed = GeneratedCopy.model_validate_json(response.text)
            _WORKING_MODEL = model_name
            return {
                "title": parsed.title,
                "description": parsed.description,
                "model_used": model_name,
            }
        except Exception as exc:
            if _WORKING_MODEL == model_name:
                _WORKING_MODEL = None
            errors.append(f"{model_name}: {exc}")
            continue

    raise HTTPException(status_code=502, detail=f"All Gemini models failed: {' | '.join(errors)}")


@app.post("/api/r2-presign")
async def create_r2_presigned_url(payload: PresignRequest):
    s3 = get_r2_client()
    suffix = Path(payload.filename).suffix or ".mp4"
    object_key = f"videos/{uuid.uuid4().hex}{suffix}"
    content_type = payload.content_type or "video/mp4"

    upload_url = s3.generate_presigned_url(
        "put_object",
        Params={"Bucket": R2_BUCKET_NAME, "Key": object_key, "ContentType": content_type},
        ExpiresIn=3600,
    )
    return {"upload_url": upload_url, "object_key": object_key, "content_type": content_type}


@app.post("/api/schedule-video")
async def schedule_video(payload: ScheduleRequest):
    if not (FB_PAGE_ID and FB_PAGE_ACCESS_TOKEN):
        raise HTTPException(status_code=500, detail="FB_PAGE_ID and FB_PAGE_ACCESS_TOKEN must be configured.")

    try:
        dt = datetime.fromisoformat(payload.scheduled_time)
        if dt.tzinfo is None:
            dt = dt.astimezone()
        dt_utc = dt.astimezone(timezone.utc)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="Formati i datës/orës është i pasaktë.") from exc

    now_utc = datetime.now(timezone.utc)
    if dt_utc < now_utc + timedelta(minutes=10):
        raise HTTPException(
            status_code=400,
            detail="Facebook kërkon që koha e postimit të jetë të paktën 10 minuta në të ardhmen.",
        )

    s3 = get_r2_client()
    file_url = s3.generate_presigned_url(
        "get_object",
        Params={"Bucket": R2_BUCKET_NAME, "Key": payload.object_key},
        ExpiresIn=3600,
    )

    scheduled_ts = int(dt_utc.timestamp())
    url = f"https://graph-video.facebook.com/{FB_GRAPH_VERSION}/{FB_PAGE_ID}/videos"
    fb_res = requests.post(
        url,
        data={
            "file_url": file_url,
            "title": payload.title,
            "description": payload.description,
            "published": "false",
            "scheduled_publish_time": scheduled_ts,
            "access_token": FB_PAGE_ACCESS_TOKEN,
        },
        timeout=120,
    )

    if not fb_res.ok:
        raise HTTPException(status_code=fb_res.status_code, detail=f"Meta Graph API error: {fb_res.text}")

    data = fb_res.json()
    fb_video_id = str(data.get("id", ""))
    target_groups_json = json.dumps(payload.group_ids)
    thumb = payload.thumbnail if payload.thumbnail.startswith("data:image/") else ""

    conn, kind = get_db()
    try:
        cur = conn.cursor()
        p = "%s" if kind == "postgres" else "?"
        cur.execute(
            f"""
            INSERT INTO videos (fb_video_id, title, description, filename, object_key, thumbnail, target_groups, shared_groups, group_statuses, scheduled_ts, scheduled_utc, created_utc)
            VALUES ({p}, {p}, {p}, {p}, {p}, {p}, {p}, {p}, {p}, {p}, {p}, {p})
            """,
            (
                fb_video_id,
                payload.title,
                payload.description,
                payload.filename,
                payload.object_key,
                thumb,
                target_groups_json,
                "[]",
                "{}",
                scheduled_ts,
                dt_utc.isoformat(),
                now_utc.isoformat(),
            ),
        )
        conn.commit()
    finally:
        release_db(conn, kind)

    return {
        "status": "scheduled",
        "video_id": fb_video_id,
        "title": payload.title,
        "scheduled_utc": dt_utc.isoformat(),
    }


@app.put("/api/videos/{video_id}/groups")
async def update_video_groups(video_id: int, payload: GroupIdsRequest):
    ids = payload.group_ids or payload.target_groups
    conn, kind = get_db()
    try:
        cur = conn.cursor()
        p = "%s" if kind == "postgres" else "?"
        cur.execute(
            f"UPDATE videos SET target_groups = {p} WHERE id = {p}",
            (json.dumps(ids), video_id),
        )
        conn.commit()
        return {"status": "updated", "count": len(ids)}
    finally:
        release_db(conn, kind)


@app.post("/api/videos/{video_id}/mark-shared")
async def mark_video_shared(video_id: int, payload: MarkSharedRequest):
    conn, kind = get_db()
    try:
        cur = conn.cursor()
        p = "%s" if kind == "postgres" else "?"
        cur.execute(f"SELECT shared_groups, group_statuses FROM videos WHERE id = {p}", (video_id,))
        row = cur.fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Videoja nuk u gjet.")

        raw_shared = row["shared_groups"] if isinstance(row, dict) else row[0]
        raw_statuses = row["group_statuses"] if isinstance(row, dict) else row[1]

        try:
            existing_shared = json.loads(raw_shared or "[]")
        except Exception:
            existing_shared = []

        try:
            statuses = json.loads(raw_statuses or "{}")
            if not isinstance(statuses, dict):
                statuses = {}
        except Exception:
            statuses = {}

        ids = list(payload.group_ids)
        if payload.group_id is not None and payload.group_id not in ids:
            ids.append(payload.group_id)

        status_val = payload.status if payload.status in {"approved", "pending", "declined"} else "approved"

        for gid in ids:
            statuses[str(gid)] = status_val
            if status_val in {"approved", "pending"}:
                if gid not in existing_shared:
                    existing_shared.append(gid)
            elif status_val == "declined":
                existing_shared = [x for x in existing_shared if x != gid]

        cur.execute(
            f"UPDATE videos SET shared_groups = {p}, group_statuses = {p} WHERE id = {p}",
            (json.dumps(existing_shared), json.dumps(statuses), video_id),
        )
        conn.commit()
        return {
            "status": "updated",
            "shared_group_ids": existing_shared,
            "group_statuses": statuses,
        }
    finally:
        release_db(conn, kind)


@app.put("/api/videos/{video_id}")
async def update_scheduled_video(video_id: int, payload: VideoUpdateRequest):
    conn, kind = get_db()
    try:
        cur = conn.cursor()
        p = "%s" if kind == "postgres" else "?"
        cur.execute(f"SELECT * FROM videos WHERE id = {p}", (video_id,))
        row = cur.fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Videoja nuk u gjet.")
        video_row = dict(row)

        now_utc = datetime.now(timezone.utc)
        if video_row["scheduled_ts"] <= int(now_utc.timestamp()):
            raise HTTPException(status_code=400, detail="Videot e postuara nuk mund të editohen.")

        try:
            dt = datetime.fromisoformat(payload.scheduled_time)
            if dt.tzinfo is None:
                dt = dt.astimezone()
            dt_utc = dt.astimezone(timezone.utc)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail="Formati i datës/orës është i pasaktë.") from exc

        if dt_utc < now_utc + timedelta(minutes=10):
            raise HTTPException(
                status_code=400,
                detail="Koha e planifikuar duhet të jetë të paktën 10 minuta në të ardhmen.",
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
                fb_note = " (U ruajt lokalisht; Meta nuk lejoi ndryshimin në API)"

        cur.execute(
            f"UPDATE videos SET title = {p}, description = {p}, scheduled_ts = {p}, scheduled_utc = {p} WHERE id = {p}",
            (payload.title, payload.description, new_ts, dt_utc.isoformat(), video_id),
        )
        conn.commit()
        return {"status": "updated", "message": f"U përditësua me sukses!{fb_note}"}
    finally:
        release_db(conn, kind)


@app.delete("/api/videos/{video_id}")
async def delete_scheduled_video(video_id: int):
    conn, kind = get_db()
    try:
        cur = conn.cursor()
        p = "%s" if kind == "postgres" else "?"
        cur.execute(f"SELECT * FROM videos WHERE id = {p}", (video_id,))
        row = cur.fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Videoja nuk u gjet.")
        video_row = dict(row)

        now_ts = int(datetime.now(timezone.utc).timestamp())
        if video_row["scheduled_ts"] <= now_ts:
            raise HTTPException(status_code=400, detail="Videot e postuara nuk mund të fshihen këtu.")

        fb_note = ""
        if FB_PAGE_ACCESS_TOKEN and video_row["fb_video_id"]:
            fb_url = f"https://graph.facebook.com/{FB_GRAPH_VERSION}/{video_row['fb_video_id']}"
            fb_res = requests.delete(
                fb_url,
                params={"access_token": FB_PAGE_ACCESS_TOKEN},
                timeout=30,
            )
            if not fb_res.ok:
                fb_note = " (U fshi nga lista; nëse shfaqet te Meta Business Suite, anuloje edhe atje)"

        cur.execute(f"DELETE FROM videos WHERE id = {p}", (video_id,))
        conn.commit()
        return {"status": "deleted", "message": f"Videoja u fshi!{fb_note}"}
    finally:
        release_db(conn, kind)