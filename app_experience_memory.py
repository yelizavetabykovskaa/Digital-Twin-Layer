from __future__ import annotations

import base64
import hashlib
import hmac
import json
import math
import os
import re
import secrets
import sqlite3
import time
import uuid
import shutil
import tempfile
import zipfile
from contextvars import ContextVar
from datetime import datetime, timedelta
import urllib.error
import urllib.request
from pathlib import Path
from zoneinfo import ZoneInfo
from typing import Any

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from starlette.background import BackgroundTask
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from google import genai
from google.genai import types
from gemini_key_router import GeminiKeyRouter, looks_like_daily_quota



ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "memory_data"
VIDEO_DIR = DATA_DIR / "videos"
CARD_DIR = DATA_DIR / "cards"
DB_PATH = DATA_DIR / "memory.sqlite3"
PROMPT_PATH = ROOT / "memory_card_prompt.md"
FRONTEND_PATH = ROOT / "site_3D_brain_SELF_cloudflare.html"
ACCOUNT_DATA_DIR = DATA_DIR / "accounts"
EXPORT_DIR = DATA_DIR / "exports"
DELETED_DEMO_ADMIN_FLAG = DATA_DIR / ".demo_admin_deleted"

for directory in (DATA_DIR, VIDEO_DIR, CARD_DIR, ACCOUNT_DATA_DIR, EXPORT_DIR):
    directory.mkdir(parents=True, exist_ok=True)

# Authenticated requests are isolated at the storage layer.
# admin keeps the historical database so existing local memories remain available.
_current_owner: ContextVar[str] = ContextVar("self_current_owner", default="")
_current_session_token: ContextVar[str] = ContextVar("self_current_session_token", default="")

def _owner_storage_key(owner: str) -> str:
    # Exact spelling matters: Lisa, lisa and LISA are different accounts.
    return hashlib.sha256((owner or "").encode("utf-8")).hexdigest()[:24]

def _legacy_owner_storage_key(owner: str) -> str:
    # Builds before the case-sensitive account update used casefold().
    return hashlib.sha256((owner or "").casefold().encode("utf-8")).hexdigest()[:24]

def _owner_root(owner: str) -> Path:
    owner = (owner or "").strip()
    exact = ACCOUNT_DATA_DIR / _owner_storage_key(owner)
    if exact.exists():
        return exact

    # Preserve data for an already-existing mixed-case account created by an older build.
    # We migrate the legacy case-folded directory only if this exact account is the sole
    # registered spelling for that casefold value. This avoids ever merging Lisa/lisa.
    legacy = ACCOUNT_DATA_DIR / _legacy_owner_storage_key(owner)
    if legacy != exact and legacy.exists():
        try:
            with auth_db() as conn:
                names = [str(r["username"]) for r in conn.execute("SELECT username FROM users").fetchall()]
            matches = [name for name in names if name.casefold() == owner.casefold()]
            if matches == [owner]:
                shutil.move(str(legacy), str(exact))
        except Exception:
            pass

    exact.mkdir(parents=True, exist_ok=True)
    return exact

def _owner_db_path(owner: str) -> Path:
    if not owner or owner == "admin":
        return DB_PATH
    return _owner_root(owner) / "memory.sqlite3"


def _owner_asset_dirs(owner: str) -> tuple[Path, Path]:
    """Return per-account video/card directories. Admin keeps legacy shared dirs for compatibility."""
    owner = (owner or "").strip()
    if not owner or owner == "admin":
        VIDEO_DIR.mkdir(parents=True, exist_ok=True)
        CARD_DIR.mkdir(parents=True, exist_ok=True)
        return VIDEO_DIR, CARD_DIR
    root = _owner_root(owner)
    video_dir = root / "videos"
    card_dir = root / "cards"
    video_dir.mkdir(parents=True, exist_ok=True)
    card_dir.mkdir(parents=True, exist_ok=True)
    return video_dir, card_dir

def _current_video_dir() -> Path:
    return _owner_asset_dirs(_current_owner.get().strip())[0]

def _current_card_dir() -> Path:
    return _owner_asset_dirs(_current_owner.get().strip())[1]

def _find_owner_source_video(owner: str, video_id: str) -> Path | None:
    video_dir, _ = _owner_asset_dirs(owner)
    for path in sorted(video_dir.glob(f"{video_id}.*")):
        if path.is_file():
            return path
    # Legacy compatibility for data created before per-account media isolation.
    if video_dir != VIDEO_DIR:
        for path in sorted(VIDEO_DIR.glob(f"{video_id}.*")):
            if path.is_file():
                return path
    return None

def auth_db() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


# Project-aware Gemini API key rotation.
# IMPORTANT: Google applies Gemini quotas per Cloud project, not per individual API key.
# Keys from the same project share the same free-tier quota.
gemini_key_router = GeminiKeyRouter(DATA_DIR / "gemini_key_state.json")
GEMINI_API_KEYS = [entry.key for entry in gemini_key_router.entries]
GEMINI_API_KEY_PROJECTS = [entry.project for entry in gemini_key_router.entries]
_gemini_file_session_locked: ContextVar[bool] = ContextVar("gemini_file_session_locked", default=False)

# Gemini still analyzes VIDEO + AUDIO and creates semantic memory.
# Image generation is handled by Cloudflare Workers AI.
CLOUDFLARE_ACCOUNT_ID = os.getenv("CLOUDFLARE_ACCOUNT_ID", "").strip()
CLOUDFLARE_API_TOKEN = os.getenv("CLOUDFLARE_API_TOKEN", "").strip()
CLOUDFLARE_IMAGE_MODEL = os.getenv(
    "CLOUDFLARE_IMAGE_MODEL",
    "@cf/black-forest-labs/flux-1-schnell",
).strip()
try:
    CLOUDFLARE_IMAGE_STEPS = max(1, min(int(os.getenv("CLOUDFLARE_IMAGE_STEPS", "4")), 8))
except ValueError:
    CLOUDFLARE_IMAGE_STEPS = 4

if not CLOUDFLARE_ACCOUNT_ID:
    raise RuntimeError(
        "CLOUDFLARE_ACCOUNT_ID is not set. "
        "In PowerShell use: $env:CLOUDFLARE_ACCOUNT_ID=\"YOUR_ACCOUNT_ID\""
    )
if not CLOUDFLARE_API_TOKEN:
    raise RuntimeError(
        "CLOUDFLARE_API_TOKEN is not set. "
        "In PowerShell use: $env:CLOUDFLARE_API_TOKEN=\"YOUR_TOKEN\""
    )

ANALYSIS_MODELS = list(dict.fromkeys(filter(None, [
    os.getenv("ANALYSIS_MODEL"),
    "gemini-3.6-flash",
    "gemini-3.5-flash",
    "gemini-3.5-flash-lite",
])))
EMBED_MODEL = os.getenv("EMBED_MODEL", "gemini-embedding-001")

# Segmentation modes for research / ablation.
SEGMENTS_PER_VIDEO = 20  # uniform baseline only
ADAPTIVE_MIN_SEGMENTS = int(os.getenv("ADAPTIVE_MIN_SEGMENTS", "12"))
ADAPTIVE_MAX_SEGMENTS = int(os.getenv("ADAPTIVE_MAX_SEGMENTS", "25"))
DEFAULT_SEGMENTATION = os.getenv("DEFAULT_SEGMENTATION", "adaptive").strip().lower()
if DEFAULT_SEGMENTATION not in {"adaptive", "uniform"}:
    DEFAULT_SEGMENTATION = "adaptive"
HYBRID_ALPHA = float(os.getenv("HYBRID_ALPHA", "0.65"))

# Fast hierarchical memory routing.
# Instead of comparing the question against every card in the whole profile,
# SELF first ranks whole memories/videos by semantic meaning of their title,
# tags and generated-card summaries. Detailed card retrieval then runs only
# inside the best matching memories.
MEMORY_ROUTE_TOP_K = max(1, min(int(os.getenv("MEMORY_ROUTE_TOP_K", "3")), 8))
MEMORY_ROUTE_EXPAND_K = max(MEMORY_ROUTE_TOP_K, min(int(os.getenv("MEMORY_ROUTE_EXPAND_K", "5")), 12))
MEMORY_ROUTE_DENSE_WEIGHT = float(os.getenv("MEMORY_ROUTE_DENSE_WEIGHT", "0.70"))
MEMORY_ROUTE_SPARSE_WEIGHT = 1.0 - MEMORY_ROUTE_DENSE_WEIGHT
MEMORY_ROUTE_WEAK_SCORE = float(os.getenv("MEMORY_ROUTE_WEAK_SCORE", "0.16"))

# Per-account in-process routing index. It is rebuilt automatically whenever
# that account's SQLite file changes, so imports/encodes/tag edits are picked up.
_memory_route_cache: dict[str, dict[str, Any]] = {}
PROMPT_VERSION = os.getenv("SELF_PROMPT_VERSION", "SELF-EXP-v6.0-adaptive")
ANALYSIS_TEMPERATURE = float(os.getenv("ANALYSIS_TEMPERATURE", "0.0"))
ANALYSIS_SEED = os.getenv("ANALYSIS_SEED", "").strip()

# Default is FULL MODE: all 20 cards.
# For a one-card test, launch with:
# $env:TEST_MODE="true"
TEST_MODE = os.getenv("TEST_MODE", "false").strip().lower() in {
    "1",
    "true",
    "yes",
    "on",
}


GEMINI_RETRY_DELAYS = (2, 4, 8, 16, 30, 30)


def _gemini_status_code(exc: Exception) -> int | None:
    """
    Best-effort extraction of an HTTP/gRPC-like status code from google-genai exceptions.
    """
    for attr in ("status_code", "code"):
        value = getattr(exc, attr, None)

        if isinstance(value, int):
            return value

        # Some exception types expose enum-ish values or callables.
        if callable(value):
            try:
                value = value()
            except Exception:
                value = None

        if isinstance(value, int):
            return value

        # Enum-like object with numeric .value.
        numeric = getattr(value, "value", None)
        if isinstance(numeric, int):
            return numeric

    # Fallback: inspect exception text, which commonly contains "503 UNAVAILABLE", etc.
    message = str(exc)
    match = re.search(r"\b(429|500|502|503|504)\b", message)
    if match:
        return int(match.group(1))

    return None


def _is_retryable_gemini_error(exc: Exception) -> bool:
    return _gemini_status_code(exc) in {429, 500, 502, 503, 504}


def gemini_call_with_retry(operation, *, label: str):
    """Run a Gemini SDK operation with backoff and project-aware key rotation."""
    global client
    attempts = len(GEMINI_RETRY_DELAYS) + 1

    for attempt in range(attempts):
        try:
            return operation()

        except Exception as exc:
            code = _gemini_status_code(exc)
            if not _is_retryable_gemini_error(exc):
                raise

            # RPD quota is project-scoped. Mark the entire project unavailable until
            # the official daily reset (midnight Pacific). During a Gemini Files
            # session we must re-upload the video after switching project, so let
            # the outer video helper handle rotation instead of changing client here.
            if code == 429 and looks_like_daily_quota(exc):
                gemini_key_router.mark_daily_exhausted(reason=str(exc)[:300])
                if _gemini_file_session_locked.get():
                    raise
                client = gemini_key_router.rotate(
                    prefer_new_project=True, reason=f"{label}: daily quota exhausted"
                )
                print(f"[Gemini retry] {label}: switched project after daily quota.")
                continue

            if attempt >= len(GEMINI_RETRY_DELAYS):
                # Persistent 429 can also be RPM/TPM. Outside a file session, try
                # another available project once after normal backoff is exhausted.
                if code == 429 and not _gemini_file_session_locked.get():
                    try:
                        client = gemini_key_router.rotate(
                            prefer_new_project=True, reason=f"{label}: persistent 429"
                        )
                        return operation()
                    except Exception:
                        pass
                raise RuntimeError(
                    f"{label} failed after {attempts} attempts. "
                    f"Last Gemini error: {exc}"
                ) from exc

            delay = GEMINI_RETRY_DELAYS[attempt]
            print(
                f"[Gemini retry] {label}: transient error "
                f"{code or 'unknown'}; retry {attempt + 1}/{len(GEMINI_RETRY_DELAYS)} "
                f"in {delay}s"
            )
            time.sleep(delay)


def gemini_generate_with_fallback(*, contents: Any, label: str, response_json: bool = False):
    """
    Try current Gemini Flash models in order.
    Transient failures are retried per model; unavailable/retired models fall through.
    """
    errors: list[str] = []

    for model in ANALYSIS_MODELS:
        try:
            def operation():
                kwargs: dict[str, Any] = {
                    "model": model,
                    "contents": contents,
                }
                config_kwargs: dict[str, Any] = {"temperature": ANALYSIS_TEMPERATURE}
                if ANALYSIS_SEED:
                    try:
                        config_kwargs["seed"] = int(ANALYSIS_SEED)
                    except ValueError:
                        pass
                if response_json:
                    config_kwargs["response_mime_type"] = "application/json"
                kwargs["config"] = types.GenerateContentConfig(**config_kwargs)
                return client.models.generate_content(**kwargs)

            return gemini_call_with_retry(
                operation,
                label=f"{label} [{model}]",
            )
        except Exception as exc:
            errors.append(f"{model}: {exc}")
            print(f"[Gemini fallback] {model} failed; trying next model.")

    raise RuntimeError(
        f"{label} failed on all configured Gemini models. "
        + " | ".join(errors)
    )


client = gemini_key_router.client
app = FastAPI(title="SELF Experience Memory Layer", version="6.1-hierarchical-fast-retrieval")

# The HTML may be opened from disk during development, so allow the local UI to call the API.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/gemini/key-rotation/status")
def gemini_key_rotation_status() -> dict[str, Any]:
    """Rotation status without exposing full API keys."""
    return gemini_key_router.status()


class AskRequest(BaseModel):
    question: str
    top_k: int = 5
    retrieval_mode: str = "hybrid"
    alpha: float = HYBRID_ALPHA


class TagsUpdateRequest(BaseModel):
    tags: list[str]


class ChatHistoryItem(BaseModel):
    role: str
    content: str


class SelfChatRequest(BaseModel):
    message: str
    history: list[ChatHistoryItem] = Field(default_factory=list)
    top_k: int = 8
    chat_id: str = ""
    owner: str = "public"


class ChatSessionCreate(BaseModel):
    owner: str = "public"
    title: str = ""


class ChatTitleUpdate(BaseModel):
    owner: str = "public"
    title: str


class ChatMessageAppend(BaseModel):
    owner: str = "public"
    role: str = "assistant"
    content: str
    meta: dict[str, Any] = Field(default_factory=dict)


class CorrectionScriptRequest(BaseModel):
    message: str
    relation_type: str = "correction"
    related_card_ids: list[str] = Field(default_factory=list)
    contradiction_summary: str = ""
    history: list[ChatHistoryItem] = Field(default_factory=list)


class EpisodeDescriptionUpdate(BaseModel):
    description: str = ""


class AuthLoginRequest(BaseModel):
    username: str
    password: str



class ProfileExportRequest(BaseModel):
    frontend_profile: dict[str, Any] = Field(default_factory=dict)
    memory_slots: dict[str, Any] = Field(default_factory=dict)
    include_source_videos: bool = True


class AuthRegisterRequest(BaseModel):
    username: str
    password: str


class TranslateUIRequest(BaseModel):
    texts: list[str] = Field(default_factory=list)
    target_language: str = "ru"


def _normalize_username(value: str) -> str:
    username = (value or "").strip()
    if not re.fullmatch(r"[\w.-]{3,40}", username, flags=re.UNICODE):
        raise HTTPException(
            status_code=400,
            detail="Username must be 3-40 characters and contain only letters, numbers, _, . or -",
        )
    return username


def _hash_password(password: str, salt_hex: str | None = None) -> tuple[str, str]:
    # Hashing itself works for login verification; password-length validation belongs to registration.
    if not isinstance(password, str) or password == "":
        raise HTTPException(status_code=400, detail="Password must not be empty")
    salt = bytes.fromhex(salt_hex) if salt_hex else secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, 210_000)
    return salt.hex(), digest.hex()


def _verify_password(password: str, salt_hex: str, expected_hex: str) -> bool:
    try:
        _salt, actual_hex = _hash_password(password, salt_hex)
        return hmac.compare_digest(actual_hex, expected_hex)
    except Exception:
        return False


def normalize_tags(values: list[str] | str) -> list[str]:
    if isinstance(values, str):
        raw = re.split(r"[,;\n]+", values)
    else:
        raw = values
    result: list[str] = []
    seen: set[str] = set()
    for value in raw:
        tag = str(value).strip().lstrip("#").strip()
        if not tag:
            continue
        key = tag.casefold()
        if key in seen:
            continue
        seen.add(key)
        result.append(tag[:64])
        if len(result) >= 30:
            break
    return result


def db() -> sqlite3.Connection:
    owner = _current_owner.get().strip()
    conn = sqlite3.connect(_owner_db_path(owner))
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    with db() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS videos (
                video_id TEXT PRIMARY KEY,
                title TEXT NOT NULL DEFAULT '',
                tags_json TEXT NOT NULL DEFAULT '[]',
                filename TEXT NOT NULL,
                duration_sec REAL NOT NULL,
                width INTEGER NOT NULL,
                height INTEGER NOT NULL,
                created_at REAL NOT NULL,
                memory_datetime REAL NOT NULL DEFAULT 0,
                memory_datetime_iso TEXT NOT NULL DEFAULT '',
                memory_datetime_source TEXT NOT NULL DEFAULT 'upload',
                memory_datetime_evidence TEXT NOT NULL DEFAULT '',
                memory_datetime_confidence TEXT NOT NULL DEFAULT 'LOW'
            );

            CREATE TABLE IF NOT EXISTS memory_cards (
                card_id TEXT PRIMARY KEY,
                video_id TEXT NOT NULL,
                segment_index INTEGER NOT NULL,
                start_percent REAL NOT NULL,
                end_percent REAL NOT NULL,
                start_sec REAL NOT NULL,
                end_sec REAL NOT NULL,
                summary TEXT NOT NULL,
                visual_facts_json TEXT NOT NULL,
                audio_context TEXT NOT NULL,
                theses_json TEXT NOT NULL,
                confidence_json TEXT NOT NULL,
                generation_prompt TEXT NOT NULL,
                image_path TEXT NOT NULL,
                embedding_json TEXT NOT NULL,
                created_at REAL NOT NULL,
                FOREIGN KEY(video_id) REFERENCES videos(video_id)
            );

            CREATE INDEX IF NOT EXISTS idx_memory_cards_video
            ON memory_cards(video_id, segment_index);

            CREATE TABLE IF NOT EXISTS correction_events (
                correction_id TEXT PRIMARY KEY,
                correction_video_id TEXT NOT NULL,
                relation_type TEXT NOT NULL DEFAULT 'correction',
                related_card_ids_json TEXT NOT NULL DEFAULT '[]',
                trigger_message TEXT NOT NULL DEFAULT '',
                contradiction_summary TEXT NOT NULL DEFAULT '',
                script_json TEXT NOT NULL DEFAULT '{}',
                created_at REAL NOT NULL
            );

            CREATE TABLE IF NOT EXISTS users (
                username TEXT PRIMARY KEY,
                password_salt TEXT NOT NULL,
                password_hash TEXT NOT NULL,
                created_at REAL NOT NULL
            );

            DROP INDEX IF EXISTS idx_users_username_nocase;

            CREATE UNIQUE INDEX IF NOT EXISTS idx_users_username_exact
            ON users(username COLLATE BINARY);

            CREATE TABLE IF NOT EXISTS auth_sessions (
                token_hash TEXT PRIMARY KEY,
                username TEXT NOT NULL,
                created_at REAL NOT NULL,
                expires_at REAL NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_auth_sessions_username
            ON auth_sessions(username, expires_at);

            CREATE TABLE IF NOT EXISTS chat_sessions (
                chat_id TEXT PRIMARY KEY,
                owner TEXT NOT NULL DEFAULT 'public',
                title TEXT NOT NULL DEFAULT 'Новый чат',
                created_at REAL NOT NULL,
                updated_at REAL NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_chat_sessions_owner_updated
            ON chat_sessions(owner, updated_at DESC);

            CREATE TABLE IF NOT EXISTS chat_messages (
                message_id TEXT PRIMARY KEY,
                chat_id TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                meta_json TEXT NOT NULL DEFAULT '{}',
                created_at REAL NOT NULL,
                FOREIGN KEY(chat_id) REFERENCES chat_sessions(chat_id)
            );

            CREATE INDEX IF NOT EXISTS idx_chat_messages_chat_created
            ON chat_messages(chat_id, created_at);
            """
        )

        # Safe migrations for databases created by earlier versions.
        video_columns = {
            row["name"]
            for row in conn.execute("PRAGMA table_info(videos)").fetchall()
        }
        if "title" not in video_columns:
            conn.execute("ALTER TABLE videos ADD COLUMN title TEXT NOT NULL DEFAULT ''")
        if "tags_json" not in video_columns:
            conn.execute("ALTER TABLE videos ADD COLUMN tags_json TEXT NOT NULL DEFAULT '[]'")
        video_migrations = {
            "memory_type": "TEXT NOT NULL DEFAULT 'experience'",
            "relation_type": "TEXT NOT NULL DEFAULT ''",
            "correction_of_json": "TEXT NOT NULL DEFAULT '[]'",
            "correction_trigger": "TEXT NOT NULL DEFAULT ''",
            "correction_summary": "TEXT NOT NULL DEFAULT ''",
            "correction_script_json": "TEXT NOT NULL DEFAULT '{}'",
            "memory_datetime": "REAL NOT NULL DEFAULT 0",
            "memory_datetime_iso": "TEXT NOT NULL DEFAULT ''",
            "memory_datetime_source": "TEXT NOT NULL DEFAULT 'upload'",
            "memory_datetime_evidence": "TEXT NOT NULL DEFAULT ''",
            "memory_datetime_confidence": "TEXT NOT NULL DEFAULT 'LOW'",
            "segmentation_method": "TEXT NOT NULL DEFAULT 'uniform'",
            "segmentation_config_json": "TEXT NOT NULL DEFAULT '{}'",
            "analysis_model": "TEXT NOT NULL DEFAULT ''",
            "embedding_model": "TEXT NOT NULL DEFAULT ''",
            "prompt_version": "TEXT NOT NULL DEFAULT ''",
            "analysis_temperature": "REAL NOT NULL DEFAULT 0",
            "analysis_seed": "TEXT NOT NULL DEFAULT ''",
        }
        for column, ddl in video_migrations.items():
            if column not in video_columns:
                conn.execute(f"ALTER TABLE videos ADD COLUMN {column} {ddl}")

        existing = {
            row["name"]
            for row in conn.execute("PRAGMA table_info(memory_cards)").fetchall()
        }

        migrations = {
            # Rich Experience Unit fields. Existing databases are migrated in place.
            "context": "TEXT NOT NULL DEFAULT ''",
            "situation": "TEXT NOT NULL DEFAULT ''",
            "before_state": "TEXT NOT NULL DEFAULT ''",
            "decision": "TEXT NOT NULL DEFAULT ''",
            "decision_source": "TEXT NOT NULL DEFAULT 'none'",
            "action": "TEXT NOT NULL DEFAULT ''",
            "outcome": "TEXT NOT NULL DEFAULT ''",
            "after_state": "TEXT NOT NULL DEFAULT ''",
            "goals_json": "TEXT NOT NULL DEFAULT '[]'",
            "constraints_json": "TEXT NOT NULL DEFAULT '[]'",
            "uncertainties_json": "TEXT NOT NULL DEFAULT '[]'",
            "entities_json": "TEXT NOT NULL DEFAULT '[]'",
            "causal_links_json": "TEXT NOT NULL DEFAULT '[]'",
            "previous_card_id": "TEXT NOT NULL DEFAULT ''",
            "next_card_id": "TEXT NOT NULL DEFAULT ''",
            "user_description": "TEXT NOT NULL DEFAULT ''",
            "episode_source": "TEXT NOT NULL DEFAULT 'generated'",
            "segmentation_method": "TEXT NOT NULL DEFAULT 'uniform'",
            "segmentation_confidence": "REAL NOT NULL DEFAULT 0",
            "event_boundaries_json": "TEXT NOT NULL DEFAULT '{}'",
            "source_evidence_json": "TEXT NOT NULL DEFAULT '[]'",
            "temporal_relation_type": "TEXT NOT NULL DEFAULT 'next'",
            "memory_tokens": "INTEGER NOT NULL DEFAULT 0",
            "embedding_bytes": "INTEGER NOT NULL DEFAULT 0",
            "image_bytes": "INTEGER NOT NULL DEFAULT 0",
            "memory_bytes_total": "INTEGER NOT NULL DEFAULT 0",
            "memory_units_normalized": "REAL NOT NULL DEFAULT 0",
            "prompt_version": "TEXT NOT NULL DEFAULT ''",
            "analysis_model": "TEXT NOT NULL DEFAULT ''",
            "embedding_model": "TEXT NOT NULL DEFAULT ''",
            "analysis_temperature": "REAL NOT NULL DEFAULT 0",
            "analysis_seed": "TEXT NOT NULL DEFAULT ''",
            "experiment_config_json": "TEXT NOT NULL DEFAULT '{}'",
        }

        for column, ddl in migrations.items():
            if column not in existing:
                conn.execute(
                    f"ALTER TABLE memory_cards ADD COLUMN {column} {ddl}"
                )

        # Keep the local demo account and enforce the current demo password.
        # If the user explicitly deletes the demo account, a tombstone flag prevents
        # it from being recreated on the next backend restart.
        demo = conn.execute(
            "SELECT username FROM users WHERE username = ?", ("admin",)
        ).fetchone()
        if not DELETED_DEMO_ADMIN_FLAG.exists():
            salt, pwd_hash = _hash_password("12345678")
            if not demo:
                conn.execute(
                    "INSERT INTO users(username,password_salt,password_hash,created_at) VALUES(?,?,?,?)",
                    ("admin", salt, pwd_hash, time.time()),
                )
            else:
                conn.execute(
                    "UPDATE users SET password_salt=?, password_hash=? WHERE username=?",
                    (salt, pwd_hash, "admin"),
                )


init_db()


def _ensure_user_storage(owner: str) -> None:
    owner = (owner or "").strip()
    if not owner or owner == "admin":
        return
    path = _owner_db_path(owner)
    if path.exists() and path.stat().st_size > 0:
        return
    marker = _current_owner.set(owner)
    try:
        init_db()
    finally:
        _current_owner.reset(marker)


def _issue_session(username: str) -> str:
    raw = secrets.token_urlsafe(40)
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()
    now = time.time()
    expires = now + 60 * 60 * 24 * 30
    with auth_db() as conn:
        conn.execute("DELETE FROM auth_sessions WHERE expires_at < ?", (now,))
        conn.execute(
            "INSERT INTO auth_sessions(token_hash,username,created_at,expires_at) VALUES(?,?,?,?)",
            (digest, username, now, expires),
        )
    return raw


def _username_for_token(raw_token: str) -> str:
    token = (raw_token or "").strip()
    if not token:
        return ""
    digest = hashlib.sha256(token.encode("utf-8")).hexdigest()
    now = time.time()
    with auth_db() as conn:
        row = conn.execute(
            "SELECT username,expires_at FROM auth_sessions WHERE token_hash=?", (digest,)
        ).fetchone()
    if not row or float(row["expires_at"] or 0) <= now:
        return ""
    return str(row["username"] or "")


def _request_token(request: Request) -> str:
    header = str(request.headers.get("authorization") or "").strip()
    if header.lower().startswith("bearer "):
        return header[7:].strip()
    if request.url.path.startswith("/cards/"):
        return str(request.query_params.get("access_token") or "").strip()
    return ""


_PUBLIC_PATHS = {"/", "/app", "/health", "/auth/login", "/auth/register"}

@app.middleware("http")
async def account_isolation_middleware(request: Request, call_next):
    path = request.url.path
    # Frontend shell/auth/health are public. All personal data APIs are authenticated.
    if path in _PUBLIC_PATHS or request.method == "OPTIONS":
        return await call_next(request)
    protected_prefixes = ("/encode", "/ask", "/memory", "/experience", "/chats", "/self-chat", "/memory-correction", "/profile", "/cards/", "/auth/account", "/translate-ui", "/experiment")
    if path.startswith(protected_prefixes):
        raw = _request_token(request)
        username = _username_for_token(raw)
        if not username:
            return JSONResponse(status_code=401, content={"detail": "authentication required"})
        _ensure_user_storage(username)
        owner_marker = _current_owner.set(username)
        token_marker = _current_session_token.set(raw)
        try:
            return await call_next(request)
        finally:
            _current_session_token.reset(token_marker)
            _current_owner.reset(owner_marker)
    return await call_next(request)


def _authenticated_owner() -> str:
    owner = _current_owner.get().strip()
    if not owner:
        raise HTTPException(status_code=401, detail="authentication required")
    return owner


def _protected_card_url(image_path: str) -> str:
    if not image_path:
        return ""
    token = _current_session_token.get().strip()
    suffix = f"?access_token={token}" if token else ""
    return f"/cards/{Path(image_path).name}{suffix}"


@app.get("/cards/{filename}")
def protected_card_image(filename: str):
    owner = _authenticated_owner()
    safe_name = Path(filename).name
    with db() as conn:
        row = conn.execute(
            "SELECT image_path FROM memory_cards WHERE image_path LIKE ? LIMIT 1",
            (f"%{safe_name}",),
        ).fetchone()
    if not row:
        raise HTTPException(status_code=404, detail="image not found")
    path = Path(str(row["image_path"] or ""))
    if path.name != safe_name or not path.exists():
        raise HTTPException(status_code=404, detail="image not found")
    return FileResponse(path)


def read_card_prompt() -> str:
    if not PROMPT_PATH.exists():
        raise RuntimeError(
            f"Missing {PROMPT_PATH.name}. "
            "Put your lifestyle memory-card prompt next to app.py."
        )
    return PROMPT_PATH.read_text(encoding="utf-8")


def get_video_info(path: Path) -> tuple[float, int, int, float]:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError("Cannot open uploaded video.")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    frame_count = float(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    cap.release()

    if fps <= 0 or frame_count <= 0:
        raise RuntimeError("Could not determine video duration.")

    duration = frame_count / fps
    return duration, width, height, fps


def wait_for_file_active(uploaded: Any, timeout_sec: int = 600) -> Any:
    started = time.time()
    current = uploaded

    while True:
        state = getattr(getattr(current, "state", None), "name", None)

        if state == "ACTIVE":
            return current

        if state == "FAILED":
            raise RuntimeError("Gemini failed to process the video.")

        if time.time() - started > timeout_sec:
            raise TimeoutError("Timed out waiting for Gemini video processing.")

        time.sleep(2)
        current = client.files.get(name=current.name)


def analyze_video_with_key_rotation(
    video_path: Path,
    duration: float,
    *,
    upload_timestamp: float,
    segmentation_method: str,
    candidate_boundaries: list[float],
    include_audio: bool,
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    """Analyze one source video with automatic project failover.

    Gemini Files are project-scoped. If a project's daily quota is exhausted,
    the source video is re-uploaded with the next available project before the
    analysis is restarted. This avoids reusing a file handle across projects.
    """
    global client
    tried_projects: set[str] = set()
    last_error: Exception | None = None
    project_count = len(set(GEMINI_API_KEY_PROJECTS))

    while len(tried_projects) < project_count:
        gemini_key_router.ensure_current_available()
        project = gemini_key_router.current_project
        if project in tried_projects:
            client = gemini_key_router.rotate(
                prefer_new_project=True, reason="video analysis: next project"
            )
            project = gemini_key_router.current_project
        tried_projects.add(project)
        client = gemini_key_router.client
        uploaded = None
        lock_token = _gemini_file_session_locked.set(True)
        try:
            uploaded = gemini_call_with_retry(
                lambda: client.files.upload(file=str(video_path)),
                label=f"video upload [{project}]",
            )
            uploaded = wait_for_file_active(uploaded)
            return analyze_all_segments(
                uploaded,
                duration,
                upload_timestamp=upload_timestamp,
                segmentation_method=segmentation_method,
                candidate_boundaries=candidate_boundaries,
                include_audio=include_audio,
            )
        except Exception as exc:
            last_error = exc
            code = _gemini_status_code(exc)
            if code == 429:
                if looks_like_daily_quota(exc):
                    gemini_key_router.mark_daily_exhausted(reason=str(exc)[:300])
                try:
                    client = gemini_key_router.rotate(
                        prefer_new_project=True, reason=f"video analysis 429 on {project}"
                    )
                except Exception:
                    pass
                continue
            if code in {401, 403}:
                gemini_key_router.disable_current_key(reason=str(exc)[:300])
                try:
                    client = gemini_key_router.rotate(
                        prefer_new_project=True, reason=f"video upload/auth failure on {project}"
                    )
                except Exception:
                    pass
                continue
            raise
        finally:
            if uploaded is not None:
                try:
                    client.files.delete(name=uploaded.name)
                except Exception:
                    pass
            _gemini_file_session_locked.reset(lock_token)

    raise RuntimeError(
        f"Gemini video analysis failed on all available projects. Last error: {last_error}"
    )


def strip_json_fence(text: str) -> str:
    text = text.strip()

    if text.startswith("```"):
        lines = text.splitlines()

        if lines and lines[0].startswith("```"):
            lines = lines[1:]

        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]

        text = "\n".join(lines)

    return text.strip()



def _local_datetime_iso_from_timestamp(timestamp: float) -> str:
    """Return a local, offset-aware ISO timestamp for display/analysis anchoring."""
    return datetime.fromtimestamp(float(timestamp)).astimezone().isoformat(timespec="seconds")


def _normalize_explicit_memory_datetime(raw: Any) -> dict[str, Any]:
    """
    Normalize Gemini's top-level explicit date/time result.

    SELF only overrides the upload timestamp when BOTH an event date and an event
    time are actually stated/shown (or an explicit relative expression such as
    "today at 14:00" can be resolved against the upload timestamp). Otherwise the
    upload time remains authoritative, exactly as requested by the user.
    """
    if not isinstance(raw, dict):
        raw = {}

    date_value = str(raw.get("date", "") or "").strip()
    time_value = str(raw.get("time", "") or "").strip()
    timezone_value = str(raw.get("timezone", "") or "").strip()
    source = str(raw.get("source", "none") or "none").strip().lower()
    evidence = str(raw.get("evidence", "") or "").strip()[:1000]
    confidence = str(raw.get("confidence", "LOW") or "LOW").strip().upper()

    if source not in {"spoken", "visible_text", "both", "none"}:
        source = "none"
    if confidence not in {"HIGH", "MEDIUM", "LOW"}:
        confidence = "LOW"

    # Require an explicit full date AND time before replacing upload time.
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", date_value):
        date_value = ""
    if not re.fullmatch(r"\d{2}:\d{2}(?::\d{2})?", time_value):
        time_value = ""
    if not date_value or not time_value or source == "none":
        return {
            "has_explicit_datetime": False,
            "date": date_value,
            "time": time_value,
            "timezone": timezone_value,
            "source": "none",
            "evidence": evidence,
            "confidence": confidence,
            "iso": "",
            "timestamp": 0.0,
        }

    if len(time_value) == 5:
        time_value += ":00"

    iso_value = f"{date_value}T{time_value}"
    # Only append a timezone when Gemini gives an ISO offset or Z. Named zones are
    # stored as evidence but not guessed into an offset.
    tz = timezone_value.upper()
    if tz == "Z":
        iso_value += "+00:00"
    elif re.fullmatch(r"[+-]\d{2}:\d{2}", timezone_value):
        iso_value += timezone_value

    try:
        dt = datetime.fromisoformat(iso_value)
        if dt.tzinfo is None:
            # The backend runs on the user's machine; interpret timezone-less spoken
            # local clock time in that machine's local timezone.
            dt = dt.astimezone()
        timestamp = float(dt.timestamp())
    except Exception:
        return {
            "has_explicit_datetime": False,
            "date": date_value,
            "time": time_value,
            "timezone": timezone_value,
            "source": "none",
            "evidence": evidence,
            "confidence": confidence,
            "iso": "",
            "timestamp": 0.0,
        }

    return {
        "has_explicit_datetime": True,
        "date": date_value,
        "time": time_value,
        "timezone": timezone_value,
        "source": source,
        "evidence": evidence,
        "confidence": confidence,
        "iso": iso_value,
        "timestamp": timestamp,
    }



def _uniform_boundaries(duration_sec: float, count: int = SEGMENTS_PER_VIDEO) -> list[dict[str, float]]:
    count = max(1, int(count))
    return [
        {"start_sec": duration_sec * i / count, "end_sec": duration_sec * (i + 1) / count, "confidence": 1.0}
        for i in range(count)
    ]


def detect_scene_change_candidates(video_path: Path, duration_sec: float) -> list[float]:
    """Fast local candidate boundary detection using HSV histogram distance + frame difference.

    This is deliberately lightweight: it proposes candidates; Gemini decides semantic episode boundaries.
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return []
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    sample_step = max(1, int(round(fps * 0.5)))  # ~2 samples/sec
    prev_hist = None
    prev_gray = None
    scores: list[tuple[float, float]] = []
    frame_idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if frame_idx % sample_step:
            frame_idx += 1
            continue
        t = frame_idx / max(fps, 1e-6)
        small = cv2.resize(frame, (160, 90))
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1], None, [24, 24], [0, 180, 0, 256])
        cv2.normalize(hist, hist)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        if prev_hist is not None and prev_gray is not None:
            hist_dist = float(cv2.compareHist(prev_hist, hist, cv2.HISTCMP_BHATTACHARYYA))
            frame_diff = float(np.mean(cv2.absdiff(prev_gray, gray)) / 255.0)
            score = 0.72 * hist_dist + 0.28 * frame_diff
            scores.append((t, score))
        prev_hist, prev_gray = hist, gray
        frame_idx += 1
    cap.release()
    if not scores:
        return []
    vals = np.array([x[1] for x in scores], dtype=float)
    threshold = float(max(np.percentile(vals, 78), np.mean(vals) + 0.55 * np.std(vals)))
    raw = [(t, sc) for t, sc in scores if sc >= threshold and 0.5 < t < duration_sec - 0.5]
    raw.sort(key=lambda x: x[1], reverse=True)
    selected: list[float] = []
    min_gap = max(0.8, duration_sec / 80.0)
    for t, _ in raw:
        if all(abs(t - x) >= min_gap for x in selected):
            selected.append(t)
    selected.sort()
    return [round(x, 3) for x in selected[:80]]


def choose_adaptive_boundaries(
    uploaded_video: Any,
    duration_sec: float,
    candidates: list[float],
) -> tuple[list[dict[str, float]], float]:
    """Second-stage semantic boundary selection. Falls back to uniform on any failure."""
    target_min = max(2, min(ADAPTIVE_MIN_SEGMENTS, ADAPTIVE_MAX_SEGMENTS))
    target_max = max(target_min, ADAPTIVE_MAX_SEGMENTS)
    prompt = f"""
You are the semantic episode-boundary selector for SELF episodic memory.
Inspect the COMPLETE video and audio. Candidate scene-change times (seconds) from a fast local detector are:
{json.dumps(candidates)}

Video duration: {duration_sec:.3f}s.

Choose final semantic episode boundaries. Prefer a new episode when the task/action/topic/context changes,
not merely because the camera moves. Preserve short but meaningful events. Avoid splitting one coherent action
without reason. Aim for {target_min}-{target_max} episodes depending on semantic complexity.
You may use candidate times, slightly adjust them, or add/remove boundaries when the audiovisual evidence requires it.

Return STRICT JSON only:
{{
  "boundaries_sec": [0.0, ..., {duration_sec:.3f}],
  "confidence": 0.0
}}

Rules:
- first value MUST be 0.0 and last value MUST equal the video duration;
- values strictly increasing;
- produce {target_min}-{target_max} intervals;
- confidence is 0..1 for the segmentation as a whole.
"""
    try:
        response = gemini_generate_with_fallback(
            contents=[uploaded_video, prompt],
            label="adaptive semantic segmentation",
            response_json=True,
        )
        payload = json.loads(strip_json_fence(response.text or ""))
        vals = [float(x) for x in (payload.get("boundaries_sec") or [])]
        vals = sorted(set(max(0.0, min(duration_sec, x)) for x in vals))
        if not vals or abs(vals[0]) > 0.05:
            vals.insert(0, 0.0)
        else:
            vals[0] = 0.0
        if abs(vals[-1] - duration_sec) > 0.05:
            vals.append(duration_sec)
        else:
            vals[-1] = duration_sec
        intervals = len(vals) - 1
        if intervals < target_min or intervals > target_max:
            raise ValueError(f"semantic selector returned {intervals} intervals")
        boundaries = [
            {"start_sec": vals[i], "end_sec": vals[i+1], "confidence": float(payload.get("confidence", 0.7) or 0.7)}
            for i in range(intervals)
            if vals[i+1] - vals[i] >= 0.15
        ]
        if len(boundaries) < target_min:
            raise ValueError("too many degenerate intervals")
        conf = max(0.0, min(1.0, float(payload.get("confidence", 0.7) or 0.7)))
        return boundaries, conf
    except Exception as exc:
        print(f"[SELF segmentation] adaptive selection failed; uniform fallback: {exc}")
        return _uniform_boundaries(duration_sec), 0.25


def _source_evidence(item: dict[str, Any], include_audio: bool = True) -> list[str]:
    evidence: list[str] = []
    if item.get("visual_facts"):
        evidence.append("visual")
    if include_audio and str(item.get("audio_context", "")).strip():
        evidence.append("audio")
    if len(evidence) == 2:
        return ["both"]
    return evidence


def _approx_token_count(text: str) -> int:
    # Reproducible approximation for experiment accounting when a tokenizer is unavailable.
    # Uses UTF-8 bytes / 4 with a floor of one token for non-empty strings.
    b = len((text or "").encode("utf-8"))
    return 0 if b == 0 else max(1, int(math.ceil(b / 4.0)))


def calculate_memory_size_payload(segment: dict[str, Any], embedding: list[float], image_path: Path | None) -> dict[str, Any]:
    structured = retrieval_text(segment)
    tokens = _approx_token_count(structured)
    embedding_bytes = len(embedding) * 4  # float32-equivalent accounting
    image_bytes = int(image_path.stat().st_size) if image_path and image_path.exists() else 0
    text_bytes_equiv = tokens * 4
    total = text_bytes_equiv + embedding_bytes + image_bytes
    # normalized unit = KiB-equivalent; transparent and additive.
    return {
        "memory_tokens": tokens,
        "embedding_bytes": embedding_bytes,
        "image_bytes": image_bytes,
        "memory_bytes_total": total,
        "memory_units_normalized": round(total / 1024.0, 6),
    }


def _sparse_document_text(item: dict[str, Any]) -> str:
    fields = [
        item.get("summary", ""), item.get("situation", ""), item.get("action", ""),
        "; ".join(item.get("visual_facts", []) or []), item.get("audio_context", ""),
        "; ".join(item.get("entities", []) or []),
    ]
    return " ".join(str(x) for x in fields if x).lower()


def _tokenize_sparse(text: str) -> list[str]:
    return re.findall(r"[\w'-]{2,}", (text or "").lower(), flags=re.UNICODE)


def _bm25_scores(query: str, docs: list[str], k1: float = 1.5, b: float = 0.75) -> list[float]:
    """Small dependency-free BM25 implementation for hybrid retrieval."""
    tokens = [_tokenize_sparse(d) for d in docs]
    q = _tokenize_sparse(query)
    if not tokens or not q:
        return [0.0] * len(docs)
    N = len(tokens)
    avgdl = sum(len(d) for d in tokens) / max(N, 1)
    dfs = {}
    for term in set(q):
        dfs[term] = sum(1 for d in tokens if term in set(d))
    out = []
    for d in tokens:
        tf = {}
        for t in d:
            tf[t] = tf.get(t, 0) + 1
        score = 0.0
        dl = len(d)
        for term in q:
            n = dfs.get(term, 0)
            idf = math.log(1.0 + (N - n + 0.5) / (n + 0.5))
            f = tf.get(term, 0)
            if f:
                score += idf * (f * (k1 + 1.0)) / (f + k1 * (1.0 - b + b * dl / max(avgdl, 1e-9)))
        out.append(score)
    mx = max(out) if out else 0.0
    return [x / mx if mx > 0 else 0.0 for x in out]


def analyze_all_segments(
    uploaded_video: Any,
    duration_sec: float,
    upload_timestamp: float | None = None,
    *,
    segmentation_method: str = DEFAULT_SEGMENTATION,
    candidate_boundaries: list[float] | None = None,
    include_audio: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    """Analyze video/audio into variable-length evidence-grounded Experience Units."""
    upload_timestamp = float(upload_timestamp or time.time())
    upload_anchor = _local_datetime_iso_from_timestamp(upload_timestamp)
    segmentation_method = (segmentation_method or DEFAULT_SEGMENTATION).lower()
    if segmentation_method not in {"adaptive", "uniform"}:
        segmentation_method = DEFAULT_SEGMENTATION

    if segmentation_method == "adaptive":
        boundaries, segmentation_confidence = choose_adaptive_boundaries(
            uploaded_video, duration_sec, candidate_boundaries or []
        )
        actual_method = "adaptive" if len(boundaries) != SEGMENTS_PER_VIDEO or segmentation_confidence > 0.25 else "uniform"
    else:
        boundaries = _uniform_boundaries(duration_sec)
        segmentation_confidence = 1.0
        actual_method = "uniform"

    boundary_payload = [
        {"segment_index": i, "start_sec": round(x["start_sec"], 3), "end_sec": round(x["end_sec"], 3)}
        for i, x in enumerate(boundaries)
    ]
    audio_rule = (
        "Use audible speech/sounds as evidence and populate audio_context."
        if include_audio else
        "ABLATION MODE: ignore ALL audio information; audio_context MUST be empty and no field may rely on audio."
    )

    instruction = f"""
Analyze the entire video {'together with its audio' if include_audio else 'using the visual channel only'}.
The video was uploaded to SELF at {upload_anchor}. Use this timestamp ONLY to resolve an explicitly stated relative date-time.
The episode boundaries have already been selected by the SELF segmentation stage. Analyze EXACTLY these intervals:
{json.dumps(boundary_payload, ensure_ascii=False)}

For EACH interval create one evidence-grounded EXPERIENCE UNIT.
{audio_rule}

STRICT GROUNDING:
- report only facts supported by the source;
- NEVER infer hidden motives, emotions, intentions, relationships, personality, causes, location, time-of-day or identity;
- decision is allowed only when spoken or behaviorally explicit; otherwise empty;
- causal_links only when directly supported by source evidence;
- visual_facts contain only visible facts; audio_context contains only audible facts;
- if uncertain, leave the field empty and state uncertainty rather than completing the story;
- goals/constraints/outcomes must not be invented;
- entities only concrete source-supported people/objects/places;
- do not mention Tarot.

DATE/TIME:
- accept an event date/time only if BOTH calendar date and clock time are explicit in source evidence;
- otherwise source="none".

Return STRICT JSON:
{{
 "memory_datetime": {{
   "date":"YYYY-MM-DD or empty","time":"HH:MM:SS or empty","timezone":"+06:00|Z|empty",
   "source":"spoken|visible_text|both|none","evidence":"...","confidence":"HIGH|MEDIUM|LOW"
 }},
 "segments":[
  {{
   "segment_index":0,
   "summary":"","context":"","situation":"","before_state":"",
   "decision":"","decision_source":"spoken|observed_choice|inferred_from_action|none",
   "action":"","outcome":"","after_state":"",
   "goals":[],"constraints":[],"uncertainties":[],
   "visual_facts":[],"audio_context":"","entities":[],
   "causal_links":[{{"cause":"","effect":"","confidence":"HIGH|MEDIUM|LOW"}}],
   "theses":[],
   "confidence":{{"visual":"HIGH|MEDIUM|LOW","audio":"HIGH|MEDIUM|LOW","experience":"HIGH|MEDIUM|LOW","overall":"HIGH|MEDIUM|LOW"}}
  }}
 ]
}}
There must be exactly {len(boundaries)} segment objects with segment_index 0..{len(boundaries)-1}.
"""
    response = gemini_generate_with_fallback(
        contents=[uploaded_video, instruction],
        label="video experience analysis",
        response_json=True,
    )
    payload = json.loads(strip_json_fence(response.text or ""))
    analysis_model_used = str(getattr(response, "model_version", "") or (ANALYSIS_MODELS[0] if ANALYSIS_MODELS else ""))
    memory_datetime = _normalize_explicit_memory_datetime(payload.get("memory_datetime"))
    segments = payload.get("segments")
    if not isinstance(segments, list) or len(segments) != len(boundaries):
        raise RuntimeError(f"Expected {len(boundaries)} analyzed segments, got {len(segments) if isinstance(segments, list) else 'invalid JSON'}.")

    allowed_decision_sources = {"spoken", "observed_choice", "inferred_from_action", "none"}
    normalized: list[dict[str, Any]] = []
    for i, item in enumerate(segments):
        bnd = boundaries[i]
        decision_source = str(item.get("decision_source", "none")).strip().lower()
        if decision_source not in allowed_decision_sources:
            decision_source = "none"
        start_sec, end_sec = float(bnd["start_sec"]), float(bnd["end_sec"])
        seg = {
            "segment_index": i,
            "start_sec": start_sec,
            "end_sec": end_sec,
            "start_percent": round(100.0 * start_sec / max(duration_sec, 1e-9), 6),
            "end_percent": round(100.0 * end_sec / max(duration_sec, 1e-9), 6),
            "summary": str(item.get("summary", "")).strip(),
            "context": str(item.get("context", "")).strip(),
            "situation": str(item.get("situation", "")).strip(),
            "before_state": str(item.get("before_state", "")).strip(),
            "decision": str(item.get("decision", "")).strip(),
            "decision_source": decision_source,
            "action": str(item.get("action", "")).strip(),
            "outcome": str(item.get("outcome", "")).strip(),
            "after_state": str(item.get("after_state", "")).strip(),
            "goals": [str(x).strip() for x in (item.get("goals") or []) if str(x).strip()][:10],
            "constraints": [str(x).strip() for x in (item.get("constraints") or []) if str(x).strip()][:10],
            "uncertainties": [str(x).strip() for x in (item.get("uncertainties") or []) if str(x).strip()][:10],
            "visual_facts": [str(x).strip() for x in (item.get("visual_facts") or []) if str(x).strip()],
            "audio_context": str(item.get("audio_context", "")).strip() if include_audio else "",
            "theses": [str(x).strip() for x in (item.get("theses") or []) if str(x).strip()][:10],
            "entities": [str(x).strip() for x in (item.get("entities") or []) if str(x).strip()][:20],
            "causal_links": [
                {"cause": str(link.get("cause","")).strip(), "effect": str(link.get("effect","")).strip(),
                 "confidence": str(link.get("confidence","")).strip()}
                for link in (item.get("causal_links") or [])
                if isinstance(link, dict) and str(link.get("cause","")).strip() and str(link.get("effect","")).strip()
            ][:10],
            "confidence": item.get("confidence") or {},
            "segmentation_method": actual_method,
            "segmentation_confidence": float(segmentation_confidence),
            "analysis_model": analysis_model_used,
        }
        seg["source_evidence"] = _source_evidence(seg, include_audio=include_audio)
        normalized.append(seg)

    segmentation_meta = {
        "requested_method": segmentation_method,
        "segmentation_method": actual_method,
        "segmentation_confidence": float(segmentation_confidence),
        "candidate_boundaries_sec": candidate_boundaries or [],
        "episode_count": len(normalized),
        "boundaries": boundary_payload,
        "analysis_model": analysis_model_used,
        "prompt_version": PROMPT_VERSION,
    }
    return normalized, memory_datetime, segmentation_meta

def _clip_text(value: str, limit: int) -> str:
    value = (value or "").strip()
    if len(value) <= limit:
        return value
    return value[:limit].rsplit(" ", 1)[0] + "…"


def build_generation_prompt(
    base_prompt: str,
    segment: dict[str, Any],
    start_sec: float,
    end_sec: float,
) -> str:
    """
    Build a compact FLUX prompt in which the image is a substantive part of
    the Experience Unit, not decoration. The image should encode the most
    important visually supported context/action/state transition while staying
    strictly grounded in verified visual evidence.
    """
    visual_facts = [
        _clip_text(str(x), 180)
        for x in (segment.get("visual_facts") or [])[:6]
        if str(x).strip()
    ]
    theses = [
        _clip_text(str(x), 100)
        for x in (segment.get("theses") or [])[:5]
        if str(x).strip()
    ]

    summary = _clip_text(str(segment.get("summary", "")), 300)
    context = _clip_text(str(segment.get("context", "")), 220)
    situation = _clip_text(str(segment.get("situation", "")), 220)
    before_state = _clip_text(str(segment.get("before_state", "")), 180)
    action = _clip_text(str(segment.get("action", "")), 180)
    outcome = _clip_text(str(segment.get("outcome", "")), 180)
    after_state = _clip_text(str(segment.get("after_state", "")), 180)
    audio = _clip_text(str(segment.get("audio_context", "")), 180)
    style_hint = _clip_text(base_prompt, 360)

    facts_text = "; ".join(visual_facts) or "insufficient verified visual detail"
    theses_text = "; ".join(theses) or "none"

    prompt = f"""
Photorealistic cinematic EXPERIENCE MEMORY IMAGE.
This image is part of the stored experience itself, not decorative artwork.
Choose the single visually strongest moment that best preserves the real context, main action and state transition.
Natural documentary photography, realistic anatomy and proportions. No text or collage.

STYLE HINT:
{style_hint}

VIDEO SEGMENT: {segment["start_percent"]}-{segment["end_percent"]}%, about {start_sec:.2f}-{end_sec:.2f}s.

VERIFIED VISUAL FACTS — ONLY THESE MAY BECOME VISIBLE:
{facts_text}

EXPERIENCE MEANING — use only to choose composition/focus, never to invent visible details:
Context: {context or "unknown"}
Situation: {situation or "unknown"}
Before: {before_state or "unknown"}
Action: {action or "unknown"}
Outcome: {outcome or "unknown/not observed"}
After: {after_state or "unknown"}
Summary: {summary or "insufficient evidence"}
Audio context: {audio or "none"}
Theses: {theses_text}

STRICT RULES:
The pixels must remain a subset of VERIFIED VISUAL FACTS.
Do not turn audio-only, inferred decision, goal, motive, cause or outcome into visible objects/events.
Do not invent clothing, accessories, location, facial expression, relationships, time of day or decorative objects.
If uncertain, keep detail ambiguous with crop, blur, shadow, occlusion, distance or shallow depth of field.
One coherent realistic scene that preserves useful visual information about the experience.
""".strip()

    return _clip_text(prompt, 2048)



def build_cloudflare_safe_prompt(
    segment: dict[str, Any],
    start_sec: float,
    end_sec: float,
) -> str:
    """Build a conservative visual-only retry prompt for moderation false positives.

    This deliberately drops audio, summary, tags, and style text and keeps only
    verified visual facts. It does not try to bypass moderation; it asks for a
    neutral, non-sensitive rendering and tells the model to omit sensitive detail.
    """
    visual_facts = [
        _clip_text(str(x), 180)
        for x in (segment.get("visual_facts") or [])[:6]
        if str(x).strip()
    ]
    facts_text = "; ".join(visual_facts) or "no safe visual detail is confidently verified"

    prompt = f"""
Create a neutral, non-sensitive photorealistic documentary memory image.
Everyday-life context only. No nudity, sexual content, intimate content, graphic violence, or medical detail.

VIDEO SEGMENT:
{segment["start_percent"]}-{segment["end_percent"]}%, approximately {start_sec:.2f}-{end_sec:.2f} seconds.

VERIFIED VISUAL FACTS ONLY:
{facts_text}

RULES:
Depict only the safe, visually verified facts above.
Do not use audio-only information.
Do not invent people, clothing, body details, relationships, location, facial expression, or actions.
If any detail is sensitive or uncertain, omit it or keep it naturally obscured by crop, distance, blur, shadow, or occlusion.
One coherent realistic scene. No text, no symbols, no collage.
""".strip()
    return _clip_text(prompt, 2048)


CLOUDFLARE_RETRY_DELAYS = (2, 4, 8, 16, 30)


def generate_cloudflare_memory_card(
    prompt_text: str,
    *,
    output_path: Path,
    video_id: str,
    segment_index: int,
    safe_retry_prompt: str | None = None,
) -> dict[str, Any]:
    """Generate one JPEG memory card with Cloudflare Workers AI / FLUX.1 Schnell.

    The Cloudflare token stays server-side in environment variables.
    The API returns result.image as Base64; this function decodes and saves it locally.
    """
    prompt_text = _clip_text(prompt_text, 2048)
    if not prompt_text:
        raise ValueError("Cloudflare image prompt is empty.")

    model = CLOUDFLARE_IMAGE_MODEL
    url = (
        "https://api.cloudflare.com/client/v4/accounts/"
        f"{CLOUDFLARE_ACCOUNT_ID}/ai/run/{model}"
    )
    active_prompt = prompt_text
    used_safe_retry = False
    last_error: Exception | None = None

    for attempt in range(len(CLOUDFLARE_RETRY_DELAYS) + 1):
        payload = {
            "prompt": active_prompt,
            "steps": CLOUDFLARE_IMAGE_STEPS,
        }
        request_body = json.dumps(payload).encode("utf-8")
        request = urllib.request.Request(
            url,
            data=request_body,
            method="POST",
            headers={
                "Authorization": f"Bearer {CLOUDFLARE_API_TOKEN}",
                "Content-Type": "application/json",
                "Accept": "application/json",
            },
        )

        try:
            with urllib.request.urlopen(request, timeout=180) as response:
                raw = response.read()
            envelope = json.loads(raw.decode("utf-8"))

            if not envelope.get("success", False):
                raise RuntimeError(
                    "Cloudflare Workers AI returned success=false: "
                    + json.dumps(envelope.get("errors") or envelope, ensure_ascii=False)
                )

            result = envelope.get("result") or {}
            image_b64 = result.get("image")
            if not image_b64:
                raise RuntimeError(
                    "Cloudflare Workers AI response contains no result.image."
                )

            try:
                image_bytes = base64.b64decode(image_b64, validate=True)
            except Exception as exc:
                raise RuntimeError("Cloudflare returned invalid Base64 image data.") from exc

            if not image_bytes:
                raise RuntimeError("Cloudflare returned an empty image.")

            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_bytes(image_bytes)

            return {
                "provider": "cloudflare-workers-ai",
                "model": model,
                "steps": CLOUDFLARE_IMAGE_STEPS,
                "video_id": video_id,
                "segment_index": segment_index,
                "image_path": str(output_path),
                "bytes_saved": len(image_bytes),
                "safe_retry_used": used_safe_retry,
            }

        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")

            # Cloudflare may occasionally reject a benign memory prompt as NSFW.
            # In that case retry ONCE with a stricter visual-only, non-sensitive prompt.
            # This reduces sensitive context rather than trying to bypass moderation.
            if (
                exc.code == 400
                and safe_retry_prompt
                and not used_safe_retry
                and "NSFW" in body.upper()
            ):
                active_prompt = _clip_text(safe_retry_prompt, 2048)
                used_safe_retry = True
                print(
                    f"[Cloudflare moderation] segment {segment_index + 1}: "
                    "original prompt rejected; retrying with safe visual-only prompt."
                )
                continue

            last_error = RuntimeError(f"Cloudflare HTTP {exc.code}: {body}")
            if exc.code not in {429, 500, 502, 503, 504} or attempt >= len(CLOUDFLARE_RETRY_DELAYS):
                raise last_error from exc
        except urllib.error.URLError as exc:
            last_error = RuntimeError(f"Cloudflare network error: {exc}")
            if attempt >= len(CLOUDFLARE_RETRY_DELAYS):
                raise last_error from exc
        except (TimeoutError, json.JSONDecodeError) as exc:
            last_error = RuntimeError(f"Cloudflare response error: {exc}")
            if attempt >= len(CLOUDFLARE_RETRY_DELAYS):
                raise last_error from exc

        delay = CLOUDFLARE_RETRY_DELAYS[attempt]
        print(
            f"[Cloudflare retry] segment {segment_index + 1}: "
            f"retry in {delay}s; last error: {last_error}"
        )
        time.sleep(delay)

    raise RuntimeError(f"Cloudflare image generation failed: {last_error}")


def embed_text(text: str) -> list[float]:
    response = gemini_call_with_retry(
        lambda: client.models.embed_content(
            model=EMBED_MODEL,
            contents=text,
        ),
        label="embedding",
    )

    embeddings = getattr(response, "embeddings", None)
    if not embeddings:
        raise RuntimeError("Gemini embedding model returned no vector.")

    first = embeddings[0]
    values = getattr(first, "values", None)

    if values is None:
        raise RuntimeError("Embedding response has no values.")

    return [float(x) for x in values]


def retrieval_text(segment: dict[str, Any]) -> str:
    """Text-semantic channel of a multimodal Experience Unit.

    The generated memory image remains a first-class part of the unit and is
    passed directly to the answering vision model after retrieval. This text
    channel is used to retrieve candidate units efficiently.
    """
    causal = "; ".join(
        f"{x.get('cause', '')} -> {x.get('effect', '')}"
        for x in segment.get("causal_links", [])
        if x.get("cause") and x.get("effect")
    )

    return "\n".join(
        [
            f"User description: {segment.get('user_description', '')}",
            f"Summary: {segment.get('summary', '')}",
            f"Context: {segment.get('context', '')}",
            f"Situation: {segment.get('situation', '')}",
            f"Before state: {segment.get('before_state', '')}",
            f"Decision: {segment.get('decision', '')}",
            f"Decision source: {segment.get('decision_source', 'none')}",
            f"Action: {segment.get('action', '')}",
            f"Outcome: {segment.get('outcome', '')}",
            f"After state: {segment.get('after_state', '')}",
            "Goals: " + "; ".join(segment.get("goals", [])),
            "Constraints: " + "; ".join(segment.get("constraints", [])),
            "Uncertainties: " + "; ".join(segment.get("uncertainties", [])),
            "Entities: " + "; ".join(segment.get("entities", [])),
            "Supported causal links: " + causal,
            "Visual facts: " + "; ".join(segment.get("visual_facts", [])),
            f"Audio context: {segment.get('audio_context', '')}",
            "Theses: " + "; ".join(segment.get("theses", [])),
        ]
    ).strip()


def memory_answer_contents(answer_prompt: str, memories: list[dict[str, Any]], max_images: int = 5) -> list[Any]:
    """Build a multimodal Gemini request: structured experience + actual memory images.

    Images are deliberately sent as data, so their visual content can contribute
    to reasoning. They are meaningful memory content, but verified source fields
    remain the authority if a generated image conflicts with source evidence.
    """
    contents: list[Any] = [answer_prompt]
    used = 0
    for memory in memories:
        if used >= max_images:
            break
        image_path = Path(str(memory.get("image_path") or ""))
        if not image_path.exists() or not image_path.is_file():
            continue
        suffix = image_path.suffix.lower()
        mime_type = "image/png" if suffix == ".png" else "image/jpeg"
        contents.append(
            f"Memory image for card {memory.get('card_id')} "
            f"({memory.get('start_percent')}-{memory.get('end_percent')}%):"
        )
        contents.append(types.Part.from_bytes(data=image_path.read_bytes(), mime_type=mime_type))
        used += 1
    return contents


def cosine_similarity(a: list[float], b: list[float]) -> float:
    x = np.asarray(a, dtype=np.float32)
    y = np.asarray(b, dtype=np.float32)

    denom = float(np.linalg.norm(x) * np.linalg.norm(y))

    if denom <= 1e-12:
        return 0.0

    return float(np.dot(x, y) / denom)


@app.get("/")
def root() -> dict[str, Any]:
    return {
        "service": "SELF Experience Memory Layer",
        "version": "6.0-adaptive-research",
        "memory_unit": "adaptive semantic multimodal Experience Unit",
        "default_segmentation": DEFAULT_SEGMENTATION,
        "uniform_ablation_segments": SEGMENTS_PER_VIDEO,
        "adaptive_range": [ADAPTIVE_MIN_SEGMENTS, ADAPTIVE_MAX_SEGMENTS],
        "retrieval_default": "hybrid",
        "hybrid_alpha": HYBRID_ALPHA,
        "analysis_models": ANALYSIS_MODELS,
        "test_mode": TEST_MODE,
        "image_generator": "Cloudflare Workers AI / FLUX.1 Schnell",
        "image_model": CLOUDFLARE_IMAGE_MODEL,
        "image_steps": CLOUDFLARE_IMAGE_STEPS,
        "experience_memory": True,
        "image_is_memory_content": True,
        "frontend": "/app",
        "tarot_dependency": False,
    }


@app.get("/app", include_in_schema=False)
def frontend_app():
    if not FRONTEND_PATH.exists():
        raise HTTPException(status_code=404, detail="Frontend HTML not found next to backend.")
    # Never cache the app shell while SELF is being iterated locally.
    # This prevents an older HTML version from hiding newly added controls such as Registration.
    return FileResponse(
        FRONTEND_PATH,
        headers={
            "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
            "Pragma": "no-cache",
            "Expires": "0",
            "X-SELF-Build": "SELF-V6-ADAPTIVE-HYBRID-RESEARCH",
        },
    )


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "ok": True,
        "gemini_configured": bool(GEMINI_API_KEYS),
        "gemini_key_count": len(GEMINI_API_KEYS),
        "gemini_project_count": len(set(GEMINI_API_KEY_PROJECTS)),
        "cloudflare_configured": bool(CLOUDFLARE_ACCOUNT_ID and CLOUDFLARE_API_TOKEN),
        "analysis_models": ANALYSIS_MODELS,
        "image_model": CLOUDFLARE_IMAGE_MODEL,
        "image_steps": CLOUDFLARE_IMAGE_STEPS,
        "test_mode": TEST_MODE,
        "default_segmentation": DEFAULT_SEGMENTATION,
        "uniform_ablation_segments": SEGMENTS_PER_VIDEO,
        "hybrid_alpha": HYBRID_ALPHA,
    }


@app.post("/auth/register")
def register_account(req: AuthRegisterRequest) -> dict[str, Any]:
    username = _normalize_username(req.username)
    if len(req.password or "") < 8:
        raise HTTPException(status_code=400, detail="Password must contain at least 8 characters")
    salt, pwd_hash = _hash_password(req.password)
    with db() as conn:
        # Usernames are globally unique by exact spelling and case.
        # For example, Lisa, lisa and LISA are three different accounts.
        # The SELECT gives a friendly response; the exact UNIQUE index + IntegrityError
        # handler below also protects against simultaneous registrations.
        exists = conn.execute(
            "SELECT username FROM users WHERE username = ?", (username,)
        ).fetchone()
        if exists:
            raise HTTPException(status_code=409, detail="Username is already registered")
        try:
            conn.execute(
                "INSERT INTO users(username,password_salt,password_hash,created_at) VALUES(?,?,?,?)",
                (username, salt, pwd_hash, time.time()),
            )
        except sqlite3.IntegrityError as exc:
            raise HTTPException(status_code=409, detail="Username is already registered") from exc
    if username == "admin" and DELETED_DEMO_ADMIN_FLAG.exists():
        try:
            DELETED_DEMO_ADMIN_FLAG.unlink()
        except OSError:
            pass
    _ensure_user_storage(username)
    token = _issue_session(username)
    return {"ok": True, "username": username, "token": token}


@app.post("/auth/login")
def login_account(req: AuthLoginRequest) -> dict[str, Any]:
    username = (req.username or "").strip()
    with db() as conn:
        row = conn.execute(
            "SELECT username,password_salt,password_hash FROM users WHERE username = ?",
            (username,),
        ).fetchone()
    if not row or not _verify_password(req.password, row["password_salt"], row["password_hash"]):
        raise HTTPException(status_code=401, detail="Incorrect login or password")
    username = str(row["username"])
    _ensure_user_storage(username)
    token = _issue_session(username)
    return {"ok": True, "username": username, "token": token}


_ui_translation_cache: dict[tuple[str, str], str] = {}


@app.delete("/auth/account")
def delete_current_account() -> dict[str, Any]:
    """Permanently delete the authenticated account and all of its SELF data.

    Windows note:
    SQLite database files cannot always be removed while another request still has a
    short-lived handle open.  Deleting the file itself is unnecessary for deleting
    the user's data, so for isolated accounts we securely clear the database,
    VACUUM it, remove all media, invalidate every session and delete the username.
    The empty SQLite shell may remain on disk and is safe to reuse if the same exact
    nickname is registered again later.
    """
    owner = _authenticated_owner()

    def _clear_profile_tables(db_path: Path) -> None:
        if not db_path.exists():
            return
        conn = sqlite3.connect(db_path, timeout=10.0)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA busy_timeout=10000")
            # Stop retaining deleted content in the logical database.
            for table in ("chat_messages", "chat_sessions", "correction_events", "memory_cards", "videos"):
                try:
                    conn.execute(f"DELETE FROM {table}")
                except sqlite3.OperationalError:
                    pass
            conn.commit()
            # Best effort cleanup of WAL pages before VACUUM.
            try:
                conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            except sqlite3.OperationalError:
                pass
            try:
                conn.execute("VACUUM")
            except sqlite3.OperationalError:
                # VACUUM is an extra privacy/compaction step; the rows are already deleted.
                pass
        finally:
            conn.close()

    def _remove_tree_contents(root: Path, *, keep_names: set[str] | None = None) -> None:
        if not root.exists():
            return
        keep_names = keep_names or set()
        for child in list(root.iterdir()):
            if child.name in keep_names:
                continue
            try:
                if child.is_dir():
                    shutil.rmtree(child, ignore_errors=False)
                else:
                    child.unlink(missing_ok=True)
            except OSError:
                # Antivirus/indexers can hold a file for a fraction of a second on Windows.
                # Retry briefly instead of exposing WinError 32 to the user.
                for delay in (0.08, 0.18, 0.35, 0.60):
                    time.sleep(delay)
                    try:
                        if child.is_dir():
                            shutil.rmtree(child, ignore_errors=False)
                        else:
                            child.unlink(missing_ok=True)
                        break
                    except OSError:
                        continue

    if owner == "admin":
        # Admin uses the historical shared DB. Only personal-memory tables are cleared;
        # the auth tables for other accounts must stay intact.
        with db() as conn:
            conn.execute("PRAGMA busy_timeout=10000")
            for table in ("chat_messages", "chat_sessions", "correction_events", "memory_cards", "videos"):
                try:
                    conn.execute(f"DELETE FROM {table}")
                except sqlite3.OperationalError:
                    pass
            conn.commit()
        for directory in (VIDEO_DIR, CARD_DIR):
            _remove_tree_contents(directory)
        try:
            DELETED_DEMO_ADMIN_FLAG.write_text("deleted", encoding="utf-8")
        except OSError:
            pass
    else:
        exact_root = ACCOUNT_DATA_DIR / _owner_storage_key(owner)
        legacy_root = ACCOUNT_DATA_DIR / _legacy_owner_storage_key(owner)
        roots = []
        for candidate in (exact_root, legacy_root):
            if candidate not in roots and candidate.exists():
                roots.append(candidate)

        # Collect legacy shared-media references before clearing the profile DB.
        legacy_card_names: set[str] = set()
        legacy_video_ids: set[str] = set()
        for root in roots:
            owner_db_path = root / "memory.sqlite3"
            if owner_db_path.exists():
                try:
                    src = sqlite3.connect(owner_db_path, timeout=10.0)
                    src.row_factory = sqlite3.Row
                    src.execute("PRAGMA busy_timeout=10000")
                    try:
                        for row in src.execute("SELECT image_path FROM memory_cards").fetchall():
                            name = Path(str(row["image_path"] or "")).name
                            if name:
                                legacy_card_names.add(name)
                        for row in src.execute("SELECT video_id FROM videos").fetchall():
                            value = str(row["video_id"] or "").strip()
                            if value:
                                legacy_video_ids.add(value)
                    finally:
                        src.close()
                except Exception:
                    pass
                _clear_profile_tables(owner_db_path)

            # Remove everything except the now-empty SQLite shell. This avoids the
            # Windows file-lock failure while still deleting all user content.
            _remove_tree_contents(root, keep_names={"memory.sqlite3"})

        # Clean media created by older builds in the historical shared folders.
        for name in legacy_card_names:
            try:
                (CARD_DIR / Path(name).name).unlink(missing_ok=True)
            except OSError:
                pass
        for video_id in legacy_video_ids:
            for media_path in VIDEO_DIR.glob(f"{video_id}.*"):
                try:
                    media_path.unlink(missing_ok=True)
                except OSError:
                    pass

    # Invalidate every live token and delete the exact-case nickname. From this point
    # the same exact nickname is immediately available for a new registration.
    with auth_db() as conn:
        conn.execute("PRAGMA busy_timeout=10000")
        conn.execute("DELETE FROM auth_sessions WHERE username = ? COLLATE BINARY", (owner,))
        conn.execute("DELETE FROM users WHERE username = ? COLLATE BINARY", (owner,))
        conn.commit()

    return {"ok": True, "deleted": True, "username": owner}


@app.post("/translate-ui")
def translate_ui(req: TranslateUIRequest) -> dict[str, Any]:
    """Translate user-visible memory text without modifying the stored source data."""
    _authenticated_owner()
    lang = (req.target_language or "ru").strip().lower()
    names = {"ru": "Russian", "kk": "Kazakh", "en": "English"}
    if lang not in names:
        raise HTTPException(status_code=400, detail="Unsupported UI language")

    texts = [str(x or "")[:5000] for x in (req.texts or [])][:48]
    if not texts:
        return {"translations": []}

    translations: list[str | None] = [None] * len(texts)
    missing_idx: list[int] = []
    missing_texts: list[str] = []
    for i, value in enumerate(texts):
        if not value.strip() or value.strip() == "SELF":
            translations[i] = value
            continue
        cached = _ui_translation_cache.get((lang, value))
        if cached is not None:
            translations[i] = cached
        else:
            missing_idx.append(i)
            missing_texts.append(value)

    if missing_texts:
        prompt = f"""
Translate each item in the JSON array into {names[lang]} for a software interface.
Preserve the complete meaning, tense, uncertainty, and factual precision. Do not summarize.
Keep the product name SELF exactly as SELF. Keep hashtags as hashtags. Keep filenames, IDs,
URLs, percentages, numbers, and technical identifiers unchanged unless ordinary words around
them need translation. Do not add explanations.

Return ONLY valid JSON with exactly this structure:
{{"translations": ["...", "..."]}}
The output array must contain exactly {len(missing_texts)} strings in the same order.

INPUT:
{json.dumps(missing_texts, ensure_ascii=False)}
"""
        try:
            response = gemini_generate_with_fallback(
                contents=prompt,
                label="SELF UI translation",
                response_json=True,
            )
            payload = json.loads(response.text or "{}")
            result = payload.get("translations") if isinstance(payload, dict) else None
            if not isinstance(result, list) or len(result) != len(missing_texts):
                raise ValueError("translation response length mismatch")
            for idx, source, translated in zip(missing_idx, missing_texts, result):
                value = str(translated or source)
                _ui_translation_cache[(lang, source)] = value
                translations[idx] = value
        except Exception as exc:
            print(f"[SELF translation] fallback to source text: {exc}")
            for idx, source in zip(missing_idx, missing_texts):
                translations[idx] = source

    return {"translations": [str(x or "") for x in translations]}


@app.post("/encode")
async def encode_video(
    file: UploadFile = File(...),
    title: str = Form(""),
    tags: str = Form(""),
    memory_type: str = Form("experience"),
    relation_type: str = Form(""),
    correction_of: str = Form("[]"),
    correction_trigger: str = Form(""),
    correction_summary: str = Form(""),
    correction_script: str = Form("{}"),
    segmentation: str = Form(DEFAULT_SEGMENTATION),
    include_image: bool = Form(True),
    include_structure: bool = Form(True),
    include_audio: bool = Form(True),
    retrieval_mode: str = Form("hybrid"),
    admin_research_code: str = Form(""),
) -> dict[str, Any]:
    # Research/ablation overrides are administrator-only. Normal memory creation
    # keeps the production defaults without requiring an admin code.
    research_override = (
        (segmentation or DEFAULT_SEGMENTATION).strip().lower() != str(DEFAULT_SEGMENTATION).strip().lower()
        or bool(include_image) is not True
        or bool(include_structure) is not True
        or bool(include_audio) is not True
        or (retrieval_mode or "hybrid").strip().lower() != "hybrid"
    )
    expected_admin_code = os.getenv("SELF_RESEARCH_ADMIN_CODE", "22112010")
    if research_override and (admin_research_code or "").strip() != expected_admin_code:
        raise HTTPException(status_code=403, detail="Research Mode settings require administrator authorization")

    suffix = Path(file.filename or "video.mp4").suffix or ".mp4"
    video_id = f"VIDEO-{uuid.uuid4().hex[:10].upper()}"
    video_path = _current_video_dir() / f"{video_id}{suffix}"

    memory_type = (memory_type or "experience").strip().lower()
    if memory_type not in {"experience", "correction_experience"}:
        memory_type = "experience"
    relation_type = (relation_type or "").strip().lower()
    if relation_type not in {"correction", "exception", ""}:
        relation_type = ""
    try:
        parsed_correction_of = json.loads(correction_of or "[]")
        if not isinstance(parsed_correction_of, list):
            parsed_correction_of = []
        parsed_correction_of = [str(x).strip() for x in parsed_correction_of if str(x).strip()][:20]
    except Exception:
        parsed_correction_of = []
    try:
        parsed_correction_script = json.loads(correction_script or "{}")
        if not isinstance(parsed_correction_script, dict):
            parsed_correction_script = {}
    except Exception:
        parsed_correction_script = {}

    with video_path.open("wb") as target:
        while chunk := await file.read(1024 * 1024):
            target.write(chunk)

    uploaded = None

    try:
        duration, width, height, _fps = get_video_info(video_path)
        base_prompt = read_card_prompt()

        uploaded_at = time.time()

        requested_segmentation = (segmentation or DEFAULT_SEGMENTATION).strip().lower()
        if requested_segmentation not in {"adaptive", "uniform"}:
            requested_segmentation = DEFAULT_SEGMENTATION
        candidate_boundaries = detect_scene_change_candidates(video_path, duration) if requested_segmentation == "adaptive" else []
        segments, detected_datetime, segmentation_meta = analyze_video_with_key_rotation(
            video_path, duration, upload_timestamp=uploaded_at,
            segmentation_method=requested_segmentation,
            candidate_boundaries=candidate_boundaries,
            include_audio=bool(include_audio),
        )
        experiment_config = {
            "segmentation": requested_segmentation,
            "include_image": bool(include_image),
            "include_structure": bool(include_structure),
            "include_audio": bool(include_audio),
            "retrieval_mode": (retrieval_mode or "hybrid").lower(),
        }
        if not include_structure:
            for seg in segments:
                for key in ("context","situation","before_state","decision","action","outcome","after_state","audio_context"):
                    seg[key] = ""
                for key in ("goals","constraints","uncertainties","visual_facts","entities","causal_links","theses"):
                    seg[key] = []
        if detected_datetime.get("has_explicit_datetime"):
            memory_datetime = float(detected_datetime["timestamp"])
            memory_datetime_iso = str(detected_datetime.get("iso", ""))
            memory_datetime_source = str(detected_datetime.get("source", "spoken"))
            memory_datetime_evidence = str(detected_datetime.get("evidence", ""))[:1000]
            memory_datetime_confidence = str(detected_datetime.get("confidence", "LOW"))
        else:
            memory_datetime = uploaded_at
            memory_datetime_iso = _local_datetime_iso_from_timestamp(uploaded_at)
            memory_datetime_source = "upload"
            memory_datetime_evidence = "No complete explicit date + time found in video/audio; upload time used."
            memory_datetime_confidence = "HIGH"

        # Test mode is optional and OFF by default.
        # Normal mode processes all 20 intervals.
        segments_to_process = segments[:1] if TEST_MODE else segments

        with db() as conn:
            conn.execute(
                """
                INSERT INTO videos(
                    video_id,
                    title,
                    tags_json,
                    filename,
                    duration_sec,
                    width,
                    height,
                    created_at,
                    memory_type,
                    relation_type,
                    correction_of_json,
                    correction_trigger,
                    correction_summary,
                    correction_script_json,
                    memory_datetime,
                    memory_datetime_iso,
                    memory_datetime_source,
                    memory_datetime_evidence,
                    memory_datetime_confidence,
                    segmentation_method,
                    segmentation_config_json,
                    analysis_model,
                    embedding_model,
                    prompt_version,
                    analysis_temperature,
                    analysis_seed
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    video_id,
                    (title or Path(file.filename or video_path.name).stem).strip()[:120],
                    json.dumps(normalize_tags(tags), ensure_ascii=False),
                    file.filename or video_path.name,
                    duration,
                    width,
                    height,
                    uploaded_at,
                    memory_type,
                    relation_type,
                    json.dumps(parsed_correction_of, ensure_ascii=False),
                    (correction_trigger or "").strip()[:4000],
                    (correction_summary or "").strip()[:2000],
                    json.dumps(parsed_correction_script, ensure_ascii=False),
                    memory_datetime,
                    memory_datetime_iso,
                    memory_datetime_source,
                    memory_datetime_evidence,
                    memory_datetime_confidence,
                    segmentation_meta.get("segmentation_method", requested_segmentation),
                    json.dumps(segmentation_meta, ensure_ascii=False),
                    segmentation_meta.get("analysis_model", ANALYSIS_MODELS[0] if ANALYSIS_MODELS else ""),
                    EMBED_MODEL,
                    PROMPT_VERSION,
                    ANALYSIS_TEMPERATURE,
                    ANALYSIS_SEED,
                ),
            )

        saved_cards: list[dict[str, Any]] = []

        for segment in segments_to_process:
            i = int(segment["segment_index"])
            start_sec = float(segment["start_sec"])
            end_sec = float(segment["end_sec"])

            card_id = f"{video_id}-CARD-{i + 1:02d}"

            # Cloudflare FLUX.1 Schnell returns JPEG image data.
            card_path = _current_card_dir() / f"{card_id}.jpg"

            generation_prompt = build_generation_prompt(
                base_prompt=base_prompt,
                segment=segment,
                start_sec=start_sec,
                end_sec=end_sec,
            )

            safe_retry_prompt = build_cloudflare_safe_prompt(
                segment=segment,
                start_sec=start_sec,
                end_sec=end_sec,
            )

            cloudflare_result = {"provider": "disabled", "image_path": ""}
            if include_image:
                cloudflare_result = generate_cloudflare_memory_card(
                    generation_prompt,
                    output_path=card_path,
                    video_id=video_id,
                    segment_index=i,
                    safe_retry_prompt=safe_retry_prompt,
                )
                if not card_path.exists() or card_path.stat().st_size == 0:
                    raise RuntimeError(f"Cloudflare reported success but card file was not saved: {card_path}")
            else:
                card_path = Path("")

            semantic_text = retrieval_text(segment)
            vector = embed_text(semantic_text)
            memory_size = calculate_memory_size_payload(segment, vector, card_path if include_image else None)

            with db() as conn:
                conn.execute(
                    """
                    INSERT INTO memory_cards(
                        card_id, video_id, segment_index, start_percent, end_percent,
                        start_sec, end_sec, summary, context, situation, before_state,
                        decision, decision_source, action, outcome, after_state,
                        goals_json, constraints_json, uncertainties_json,
                        visual_facts_json, audio_context, theses_json, confidence_json,
                        entities_json, causal_links_json, previous_card_id, next_card_id,
                        segmentation_method, segmentation_confidence, event_boundaries_json, source_evidence_json, temporal_relation_type,
                        generation_prompt, image_path, embedding_json,
                        memory_tokens, embedding_bytes, image_bytes, memory_bytes_total, memory_units_normalized,
                        prompt_version, analysis_model, embedding_model, analysis_temperature, analysis_seed, experiment_config_json,
                        created_at
                    )
                    VALUES (
                        :card_id, :video_id, :segment_index, :start_percent, :end_percent,
                        :start_sec, :end_sec, :summary, :context, :situation, :before_state,
                        :decision, :decision_source, :action, :outcome, :after_state,
                        :goals_json, :constraints_json, :uncertainties_json,
                        :visual_facts_json, :audio_context, :theses_json, :confidence_json,
                        :entities_json, :causal_links_json, :previous_card_id, :next_card_id,
                        :segmentation_method, :segmentation_confidence, :event_boundaries_json, :source_evidence_json, :temporal_relation_type,
                        :generation_prompt, :image_path, :embedding_json,
                        :memory_tokens, :embedding_bytes, :image_bytes, :memory_bytes_total, :memory_units_normalized,
                        :prompt_version, :analysis_model, :embedding_model, :analysis_temperature, :analysis_seed, :experiment_config_json,
                        :created_at
                    )
                    """,
                    {
                        "card_id": card_id,
                        "video_id": video_id,
                        "segment_index": i,
                        "start_percent": segment["start_percent"],
                        "end_percent": segment["end_percent"],
                        "start_sec": start_sec,
                        "end_sec": end_sec,
                        "summary": segment["summary"],
                        "context": segment["context"],
                        "situation": segment["situation"],
                        "before_state": segment["before_state"],
                        "decision": segment["decision"],
                        "decision_source": segment["decision_source"],
                        "action": segment["action"],
                        "outcome": segment["outcome"],
                        "after_state": segment["after_state"],
                        "goals_json": json.dumps(segment["goals"], ensure_ascii=False),
                        "constraints_json": json.dumps(segment["constraints"], ensure_ascii=False),
                        "uncertainties_json": json.dumps(segment["uncertainties"], ensure_ascii=False),
                        "visual_facts_json": json.dumps(segment["visual_facts"], ensure_ascii=False),
                        "audio_context": segment["audio_context"],
                        "theses_json": json.dumps(segment["theses"], ensure_ascii=False),
                        "confidence_json": json.dumps(segment["confidence"], ensure_ascii=False),
                        "entities_json": json.dumps(segment["entities"], ensure_ascii=False),
                        "causal_links_json": json.dumps(segment["causal_links"], ensure_ascii=False),
                        "previous_card_id": f"{video_id}-CARD-{i:02d}" if i > 0 else "",
                        "next_card_id": f"{video_id}-CARD-{i + 2:02d}" if i < len(segments_to_process) - 1 else "",
                        "segmentation_method": segment.get("segmentation_method", requested_segmentation),
                        "segmentation_confidence": float(segment.get("segmentation_confidence", 0.0)),
                        "event_boundaries_json": json.dumps({"start_sec": start_sec, "end_sec": end_sec}, ensure_ascii=False),
                        "source_evidence_json": json.dumps(segment.get("source_evidence", []), ensure_ascii=False),
                        "temporal_relation_type": "next",
                        "generation_prompt": generation_prompt,
                        "image_path": str(card_path) if include_image else "",
                        "embedding_json": json.dumps(vector),
                        **memory_size,
                        "prompt_version": PROMPT_VERSION,
                        "analysis_model": segment.get("analysis_model", segmentation_meta.get("analysis_model", ANALYSIS_MODELS[0] if ANALYSIS_MODELS else "")),
                        "embedding_model": EMBED_MODEL,
                        "analysis_temperature": ANALYSIS_TEMPERATURE,
                        "analysis_seed": ANALYSIS_SEED,
                        "experiment_config_json": json.dumps(experiment_config, ensure_ascii=False),
                        "created_at": time.time(),
                    },
                )

            saved_cards.append(
                {
                    "card_id": card_id,
                    "experience_unit": True,
                    "segment_index": i,
                    "segment": f"{segment['start_percent']:.2f}-{segment['end_percent']:.2f}%",
                    "start_sec": round(start_sec, 3),
                    "end_sec": round(end_sec, 3),
                    "summary": segment["summary"],
                    "context": segment["context"],
                    "situation": segment["situation"],
                    "before_state": segment["before_state"],
                    "decision": segment["decision"],
                    "decision_source": segment["decision_source"],
                    "action": segment["action"],
                    "outcome": segment["outcome"],
                    "after_state": segment["after_state"],
                    "goals": segment["goals"],
                    "constraints": segment["constraints"],
                    "uncertainties": segment["uncertainties"],
                    "visual_facts": segment["visual_facts"],
                    "audio_context": segment["audio_context"],
                    "entities": segment["entities"],
                    "causal_links": segment["causal_links"],
                    "theses": segment["theses"],
                    "memory_datetime": memory_datetime,
                    "memory_datetime_iso": memory_datetime_iso,
                    "memory_datetime_source": memory_datetime_source,
                    # The generated image is a first-class multimodal channel of the Experience Unit.
                    "image_path": str(card_path) if include_image else "",
                    "image_url": _protected_card_url(str(card_path)) if include_image else "",
                    "segmentation_method": segment.get("segmentation_method", requested_segmentation),
                    "segmentation_confidence": segment.get("segmentation_confidence", 0.0),
                    "event_boundaries": {"start_sec": start_sec, "end_sec": end_sec},
                    "source_evidence": segment.get("source_evidence", []),
                    "temporal_relation_type": "next",
                    "memory_size": memory_size,
                    "image_role": "experience_memory_content",
                    "image_provider": cloudflare_result.get("provider"),
                    "image_model": cloudflare_result.get("model"),
                    "image_bytes": cloudflare_result.get("bytes_saved"),
                }
            )

        if memory_type == "correction_experience" and parsed_correction_of:
            with db() as conn:
                conn.execute(
                    """
                    INSERT INTO correction_events(
                        correction_id, correction_video_id, relation_type,
                        related_card_ids_json, trigger_message, contradiction_summary,
                        script_json, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        f"CORR-{uuid.uuid4().hex[:12].upper()}",
                        video_id,
                        relation_type or "correction",
                        json.dumps(parsed_correction_of, ensure_ascii=False),
                        (correction_trigger or "").strip()[:4000],
                        (correction_summary or "").strip()[:2000],
                        json.dumps(parsed_correction_script, ensure_ascii=False),
                        time.time(),
                    ),
                )

        return {
            "video_id": video_id,
            "title": (title or Path(file.filename or video_path.name).stem).strip()[:120],
            "tags": normalize_tags(tags),
            "duration_sec": round(duration, 3),
            "cards_saved": len(saved_cards),
            "expected_cards": 1 if TEST_MODE else len(segments_to_process),
            "test_mode": TEST_MODE,
            "rule": "adaptive semantic episodes by default; uniform 20x5% available for ablation",
            "segmentation": segmentation_meta,
            "experiment_config": experiment_config,
            "image_generator": "Cloudflare Workers AI / FLUX.1 Schnell",
            "image_model": CLOUDFLARE_IMAGE_MODEL,
            "experience_memory": True,
            "memory_type": memory_type,
            "relation_type": relation_type,
            "corrects_card_ids": parsed_correction_of,
            "image_is_memory_content": True,
            "experience_fields": ["context", "situation", "before_state", "decision", "action", "outcome", "after_state"],
            "cards": saved_cards,
        }

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=str(exc),
        ) from exc

    finally:
        if uploaded is not None:
            try:
                client.files.delete(name=uploaded.name)
            except Exception:
                pass


_PROFILE_JSON_COLUMNS = {
    "tags_json", "correction_of_json", "correction_script_json",
    "visual_facts_json", "theses_json", "confidence_json", "embedding_json",
    "goals_json", "constraints_json", "uncertainties_json", "entities_json",
    "causal_links_json", "related_card_ids_json", "script_json", "meta_json",
}


def _profile_json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, dict):
        return {str(k): _profile_json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_profile_json_safe(v) for v in value]
    return str(value)


def _portable_row(row: sqlite3.Row, *, card_assets: dict[str, str] | None = None,
                  video_assets: dict[str, str] | None = None) -> dict[str, Any]:
    item: dict[str, Any] = {}
    for key in row.keys():
        value = row[key]
        if key in _PROFILE_JSON_COLUMNS:
            try:
                item[key.removesuffix("_json")] = json.loads(value or ("{}" if key in {"confidence_json", "correction_script_json", "script_json", "meta_json"} else "[]"))
            except Exception:
                item[key.removesuffix("_json")] = value
            continue
        if key == "image_path":
            card_id = str(row["card_id"] or "") if "card_id" in row.keys() else ""
            item["image_path"] = (card_assets or {}).get(card_id, "")
            continue
        item[key] = value
    if video_assets and "video_id" in row.keys():
        vid = str(row["video_id"] or "")
        if vid in video_assets:
            item["source_video_path"] = video_assets[vid]
    return item


def _safe_export_name(value: str) -> str:
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", (value or "profile").strip())
    return safe[:48] or "profile"


def _find_source_video(video_id: str) -> Path | None:
    return _find_owner_source_video(_current_owner.get().strip(), video_id)


def _make_portable_sqlite(owner: str, destination: Path, card_assets: dict[str, str]) -> None:
    source_path = _owner_db_path(owner)
    src = sqlite3.connect(source_path)
    dst = sqlite3.connect(destination)
    try:
        src.backup(dst)
    finally:
        src.close()
        dst.close()

    conn = sqlite3.connect(destination)
    try:
        # Authentication credentials and live sessions are deliberately excluded.
        conn.execute("DROP TABLE IF EXISTS auth_sessions")
        conn.execute("DROP TABLE IF EXISTS users")

        # A historical admin database can contain old chat rows from other owners.
        chat_ids = [r[0] for r in conn.execute(
            "SELECT chat_id FROM chat_sessions WHERE owner=?", (owner,)
        ).fetchall()]
        if chat_ids:
            placeholders = ",".join("?" for _ in chat_ids)
            conn.execute(f"DELETE FROM chat_messages WHERE chat_id NOT IN ({placeholders})", chat_ids)
        else:
            conn.execute("DELETE FROM chat_messages")
        conn.execute("DELETE FROM chat_sessions WHERE owner<>?", (owner,))

        # Make image paths portable rather than pointing at this computer.
        rows = conn.execute("SELECT card_id FROM memory_cards").fetchall()
        for (card_id,) in rows:
            conn.execute(
                "UPDATE memory_cards SET image_path=? WHERE card_id=?",
                (card_assets.get(str(card_id), ""), card_id),
            )
        conn.commit()
        try:
            conn.execute("VACUUM")
        except Exception:
            pass
    finally:
        conn.close()


@app.post("/profile/export")
def export_personal_profile(req: ProfileExportRequest):
    owner = _authenticated_owner()
    exported_at = time.time()
    stamp = datetime.fromtimestamp(exported_at).strftime("%Y-%m-%d_%H-%M-%S")
    safe_owner = _safe_export_name(owner)
    download_name = f"SELF_profile_{safe_owner}_{stamp}.selfprofile.zip"
    archive_path = EXPORT_DIR / f"{uuid.uuid4().hex}_{download_name}"

    with db() as conn:
        videos_rows = conn.execute("SELECT * FROM videos ORDER BY created_at, video_id").fetchall()
        cards_rows = conn.execute("SELECT * FROM memory_cards ORDER BY video_id, segment_index, created_at, card_id").fetchall()
        correction_rows = conn.execute("SELECT * FROM correction_events ORDER BY created_at, correction_id").fetchall()
        chat_rows = conn.execute(
            "SELECT * FROM chat_sessions WHERE owner=? ORDER BY created_at, chat_id", (owner,)
        ).fetchall()
        chat_ids = [str(r["chat_id"]) for r in chat_rows]
        if chat_ids:
            placeholders = ",".join("?" for _ in chat_ids)
            message_rows = conn.execute(
                f"SELECT * FROM chat_messages WHERE chat_id IN ({placeholders}) ORDER BY created_at, message_id",
                chat_ids,
            ).fetchall()
        else:
            message_rows = []

    card_assets: dict[str, str] = {}
    card_files: list[tuple[Path, str]] = []
    missing_card_images: list[str] = []
    for row in cards_rows:
        path = Path(str(row["image_path"] or ""))
        if path.exists() and path.is_file():
            rel = f"assets/cards/{path.name}"
            card_assets[str(row["card_id"])] = rel
            card_files.append((path, rel))
        else:
            missing_card_images.append(str(row["card_id"] or ""))

    # A portable SELF profile must never silently lose its visual memory channel.
    if missing_card_images:
        raise HTTPException(
            status_code=409,
            detail=(
                f"Profile export stopped: {len(missing_card_images)} episode image(s) are missing on disk. "
                "Open the source account and restore/regenerate those images before saving the profile again."
            ),
        )

    video_assets: dict[str, str] = {}
    video_files: list[tuple[Path, str]] = []
    if req.include_source_videos:
        for row in videos_rows:
            vid = str(row["video_id"] or "")
            source = _find_source_video(vid)
            if source:
                rel = f"assets/videos/{source.name}"
                video_assets[vid] = rel
                video_files.append((source, rel))

    videos = [_portable_row(r, video_assets=video_assets) for r in videos_rows]
    cards = [_portable_row(r, card_assets=card_assets) for r in cards_rows]
    corrections = [_portable_row(r) for r in correction_rows]
    chats = [_portable_row(r) for r in chat_rows]
    messages = [_portable_row(r) for r in message_rows]

    profile_payload = {
        "format": "SELF Cognitive AI Layer Personal Profile",
        "schema_version": "1.0",
        "account": owner,
        "exported_at": exported_at,
        "exported_at_iso": datetime.fromtimestamp(exported_at).astimezone().isoformat(),
        "privacy": {
            "contains_personal_data": True,
            "credentials_included": False,
            "api_keys_included": False,
            "session_tokens_included": False,
        },
        "counts": {
            "memories": len(videos),
            "experience_units": len(cards),
            "corrections": len(corrections),
            "chats": len(chats),
            "chat_messages": len(messages),
        },
        "memory_model": {
            "videos": videos,
            "experience_units": cards,
            "correction_events": corrections,
        },
        "conversations": {
            "sessions": chats,
            "messages": messages,
        },
        "frontend_state": {
            "profile": _profile_json_safe(req.frontend_profile),
            "memory_slots": _profile_json_safe(req.memory_slots),
        },
        "runtime_hints": {
            "retrieval_embedding_field": "memory_model.experience_units[].embedding",
            "behavior_fields": [
                "context", "situation", "before_state", "decision", "decision_source",
                "action", "outcome", "after_state", "goals", "constraints",
                "uncertainties", "entities", "causal_links", "user_description",
            ],
            "time_fields": ["memory_datetime", "memory_datetime_iso", "created_at"],
            "relationship_sources": ["tags", "date/time", "embedding similarity", "correction events"],
            "image_paths_are_relative_to_archive": True,
        },
    }

    readme = f"""SELF Cognitive AI Layer — Personal Profile Export\n\nAccount: {owner}\nExported: {profile_payload['exported_at_iso']}\n\nThis archive is a portable representation of one person's SELF profile.\n\nMain files:\n- profile.json — complete machine-readable memory/behavior profile.\n- profile.sqlite3 — portable SQLite copy of the profile database, without passwords or auth sessions.\n- assets/cards/ — generated memory images.\n- assets/videos/ — original source videos (included when available).\n\nThe profile contains Experience Units, decisions, actions, outcomes, tags, dates, embeddings,\ncorrection/exception events, saved chats and frontend profile state.\n\nSECURITY:\nThis file contains sensitive personal data. It DOES NOT contain passwords, API keys or live session tokens.\nStore and transfer it securely.\n\nROBOT / AGENT INTEGRATION:\nA robot or another AI runtime should load profile.json (or profile.sqlite3), retrieve relevant Experience Units\nfor the current situation, and provide those memories plus correction rules to its base AI model. The export\nitself does not execute behavior; it is the portable personal memory/behavior layer used by that runtime.\n"""

    tmp_fd, tmp_name = tempfile.mkstemp(prefix="self_profile_", suffix=".sqlite3", dir=EXPORT_DIR)
    os.close(tmp_fd)
    tmp_db = Path(tmp_name)
    try:
        _make_portable_sqlite(owner, tmp_db, card_assets)
        with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
            zf.writestr("manifest.json", json.dumps({
                "format": profile_payload["format"],
                "schema_version": profile_payload["schema_version"],
                "account": owner,
                "exported_at_iso": profile_payload["exported_at_iso"],
                "entrypoint": "profile.json",
                "portable_database": "profile.sqlite3",
                "source_videos_included": bool(req.include_source_videos),
                "counts": profile_payload["counts"],
            }, ensure_ascii=False, indent=2))
            zf.writestr("profile.json", json.dumps(profile_payload, ensure_ascii=False, indent=2))
            zf.writestr("README.txt", readme)
            zf.write(tmp_db, "profile.sqlite3")
            for source, rel in card_files:
                zf.write(source, rel)
            for source, rel in video_files:
                zf.write(source, rel)
    finally:
        try:
            tmp_db.unlink(missing_ok=True)
        except Exception:
            pass

    def _cleanup_export() -> None:
        try:
            archive_path.unlink(missing_ok=True)
        except Exception:
            pass

    return FileResponse(
        archive_path,
        media_type="application/zip",
        filename=download_name,
        background=BackgroundTask(_cleanup_export),
        headers={"Cache-Control": "no-store"},
    )


_PROFILE_IMPORT_TABLES = ("videos", "memory_cards", "correction_events", "chat_sessions", "chat_messages")


def _zip_member_is_safe(name: str) -> bool:
    clean = str(name or "").replace("\\", "/")
    if not clean or clean.startswith("/"):
        return False
    parts = [part for part in clean.split("/") if part not in ("", ".")]
    return bool(parts) and all(part != ".." for part in parts)


def _copy_zip_member(zf: zipfile.ZipFile, member: str, destination: Path) -> None:
    if not _zip_member_is_safe(member):
        raise HTTPException(status_code=400, detail="unsafe path in profile archive")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with zf.open(member, "r") as src, destination.open("wb") as dst:
        shutil.copyfileobj(src, dst, length=1024 * 1024)


def _table_columns(conn: sqlite3.Connection, table: str) -> list[str]:
    return [str(row[1]) for row in conn.execute(f"PRAGMA table_info({table})").fetchall()]


def _merge_portable_profile_db(source_path: Path, owner: str, card_asset_paths: dict[str, str]) -> dict[str, int]:
    src = sqlite3.connect(source_path)
    src.row_factory = sqlite3.Row
    counts: dict[str, int] = {}
    try:
        available = {
            str(row[0])
            for row in src.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }
        missing = [name for name in ("videos", "memory_cards") if name not in available]
        if missing:
            raise HTTPException(status_code=400, detail=f"invalid SELF profile database: missing {', '.join(missing)}")

        with db() as dst:
            dst.execute("PRAGMA foreign_keys=OFF")
            try:
                for table in _PROFILE_IMPORT_TABLES:
                    if table not in available:
                        counts[table] = 0
                        continue
                    src_cols = _table_columns(src, table)
                    dst_cols = _table_columns(dst, table)
                    common = [col for col in src_cols if col in dst_cols]
                    if not common:
                        counts[table] = 0
                        continue

                    rows = src.execute(f"SELECT {','.join(common)} FROM {table}").fetchall()
                    placeholders = ",".join("?" for _ in common)
                    sql = f"INSERT OR REPLACE INTO {table} ({','.join(common)}) VALUES ({placeholders})"
                    imported = 0
                    for row in rows:
                        values = [row[col] for col in common]
                        if table == "chat_sessions" and "owner" in common:
                            values[common.index("owner")] = owner
                        if table == "memory_cards" and "image_path" in common:
                            card_id = str(row["card_id"] or "") if "card_id" in row.keys() else ""
                            portable_path = str(row["image_path"] or "")
                            asset_name = Path(portable_path.replace("\\", "/")).name
                            resolved = card_asset_paths.get(asset_name, "")
                            values[common.index("image_path")] = resolved
                        dst.execute(sql, values)
                        imported += 1
                    counts[table] = imported
                dst.commit()
            finally:
                dst.execute("PRAGMA foreign_keys=ON")
    finally:
        src.close()
    return counts



def _profile_json_to_db_values(item: dict[str, Any], dst_cols: list[str], *, image_path: str = "") -> tuple[list[str], list[Any]]:
    cols: list[str] = []
    vals: list[Any] = []
    for col in dst_cols:
        if col in {"owner"}:
            continue
        if col == "image_path":
            if image_path:
                cols.append(col); vals.append(image_path)
            elif col in item:
                cols.append(col); vals.append(str(item.get(col) or ""))
            continue
        if col in item:
            value = item.get(col)
            if col.endswith("_json") and not isinstance(value, str):
                value = json.dumps(value, ensure_ascii=False)
            cols.append(col); vals.append(value)
            continue
        if col.endswith("_json"):
            base = col[:-5]
            if base in item:
                cols.append(col); vals.append(json.dumps(item.get(base), ensure_ascii=False))
    return cols, vals

def _resolve_imported_card_asset(card: dict[str, Any], card_asset_paths: dict[str, str]) -> str:
    card_id = str(card.get("card_id") or "")
    portable = str(card.get("image_path") or "").replace("\\", "/")
    candidates = []
    if portable:
        candidates.append(Path(portable).name)
    if card_id:
        candidates.extend([f"{card_id}.jpg", f"{card_id}.jpeg", f"{card_id}.png", f"{card_id}.webp"])
    for name in candidates:
        if name in card_asset_paths:
            return card_asset_paths[name]
    if card_id:
        for name, resolved in card_asset_paths.items():
            if card_id in name:
                return resolved
    return ""

def _repair_profile_from_json(profile_payload: dict[str, Any], card_asset_paths: dict[str, str]) -> dict[str, int]:
    """Use profile.json as a second source of truth and relink every imported card image."""
    model = profile_payload.get("memory_model") or {}
    videos = model.get("videos") or []
    cards = model.get("experience_units") or []
    if not isinstance(videos, list): videos = []
    if not isinstance(cards, list): cards = []
    inserted_videos = inserted_cards = relinked_images = 0
    with db() as conn:
        conn.execute("PRAGMA foreign_keys=OFF")
        try:
            video_cols = _table_columns(conn, "videos")
            card_cols = _table_columns(conn, "memory_cards")
            for raw in videos:
                if not isinstance(raw, dict) or not str(raw.get("video_id") or ""):
                    continue
                vid = str(raw.get("video_id"))
                exists = conn.execute("SELECT 1 FROM videos WHERE video_id=?", (vid,)).fetchone()
                if not exists:
                    cols, vals = _profile_json_to_db_values(raw, video_cols)
                    if "video_id" not in cols: continue
                    ph = ",".join("?" for _ in cols)
                    conn.execute(f"INSERT OR IGNORE INTO videos ({','.join(cols)}) VALUES ({ph})", vals)
                    inserted_videos += 1
            for raw in cards:
                if not isinstance(raw, dict) or not str(raw.get("card_id") or ""):
                    continue
                cid = str(raw.get("card_id")); vid = str(raw.get("video_id") or "")
                resolved = _resolve_imported_card_asset(raw, card_asset_paths)
                exists = conn.execute("SELECT 1 FROM memory_cards WHERE card_id=?", (cid,)).fetchone()
                if exists:
                    if resolved:
                        conn.execute("UPDATE memory_cards SET image_path=? WHERE card_id=?", (resolved, cid))
                        relinked_images += 1
                    continue
                # Ensure a parent video exists even for unusual/older profile archives.
                if vid and not conn.execute("SELECT 1 FROM videos WHERE video_id=?", (vid,)).fetchone():
                    parent = next((v for v in videos if isinstance(v, dict) and str(v.get("video_id") or "") == vid), None)
                    if parent:
                        cols, vals = _profile_json_to_db_values(parent, video_cols)
                        if "video_id" in cols:
                            ph = ",".join("?" for _ in cols)
                            conn.execute(f"INSERT OR IGNORE INTO videos ({','.join(cols)}) VALUES ({ph})", vals)
                            inserted_videos += 1
                cols, vals = _profile_json_to_db_values(raw, card_cols, image_path=resolved)
                if "card_id" not in cols or "video_id" not in cols:
                    continue
                ph = ",".join("?" for _ in cols)
                conn.execute(f"INSERT OR REPLACE INTO memory_cards ({','.join(cols)}) VALUES ({ph})", vals)
                inserted_cards += 1
                if resolved: relinked_images += 1
            conn.commit()
        finally:
            conn.execute("PRAGMA foreign_keys=ON")
    return {"inserted_videos_from_json": inserted_videos, "inserted_cards_from_json": inserted_cards, "relinked_images": relinked_images}


def _import_integrity_counts() -> dict[str, int]:
    with db() as conn:
        memories = int(conn.execute("SELECT COUNT(*) FROM videos").fetchone()[0])
        cards = int(conn.execute("SELECT COUNT(*) FROM memory_cards").fetchone()[0])
        linked = int(conn.execute("SELECT COUNT(*) FROM memory_cards WHERE image_path<>''").fetchone()[0])
    existing = 0
    with db() as conn:
        for row in conn.execute("SELECT image_path FROM memory_cards WHERE image_path<>''").fetchall():
            try:
                if Path(str(row[0])).is_file(): existing += 1
            except Exception:
                pass
    return {"memories_in_account": memories, "experience_units_in_account": cards, "linked_image_paths": linked, "existing_image_files": existing}



def _find_profile_member(names: set[str], filename: str) -> str | None:
    """Find a profile file at archive root or inside one wrapper directory."""
    normalized = [(name, name.replace('\\', '/').lstrip('./')) for name in names]
    exact = [orig for orig, norm in normalized if norm == filename]
    if exact:
        return exact[0]
    matches = [(orig, norm) for orig, norm in normalized if norm.endswith('/' + filename)]
    if not matches:
        return None
    matches.sort(key=lambda item: (item[1].count('/'), len(item[1])))
    return matches[0][0]


def _profile_archive_root(member: str | None) -> str:
    if not member:
        return ''
    normalized = member.replace('\\', '/')
    if '/' not in normalized:
        return ''
    return normalized.rsplit('/', 1)[0].rstrip('/') + '/'


def _source_profile_db_counts(source_path: Path) -> dict[str, int]:
    result = {name: 0 for name in _PROFILE_IMPORT_TABLES}
    conn = sqlite3.connect(source_path)
    try:
        available = {str(row[0]) for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
        for table in result:
            if table in available:
                try:
                    result[table] = int(conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])
                except Exception:
                    result[table] = 0
    finally:
        conn.close()
    return result


def _json_profile_counts(payload: dict[str, Any]) -> dict[str, int]:
    model = payload.get('memory_model') or {}
    conv = payload.get('conversations') or {}
    def n(value: Any) -> int:
        return len(value) if isinstance(value, list) else 0
    return {
        'videos': n(model.get('videos')),
        'memory_cards': n(model.get('experience_units')),
        'correction_events': n(model.get('correction_events')),
        'chat_sessions': n(conv.get('sessions')),
        'chat_messages': n(conv.get('messages')),
    }


def _card_video_id_from_filename(filename: str) -> tuple[str, str, int]:
    """Recover IDs from normal SELF image names such as VIDEO-...-CARD-01.jpg."""
    stem = Path(filename).stem
    m = re.match(r"^(.*?)-(?:CARD)-(\d+)$", stem, re.I)
    if m:
        return m.group(1), stem, max(0, int(m.group(2)) - 1)
    m = re.match(r"^(.*?)-(?:EP)-([A-Za-z0-9]+)$", stem, re.I)
    if m:
        return m.group(1), stem, 9999
    # Unknown legacy image: keep it importable in a recovered group.
    digest = hashlib.sha256(filename.encode('utf-8', 'ignore')).hexdigest()[:10].upper()
    return f"RECOVERED-{digest}", f"RECOVERED-{digest}-CARD-01", 0


def _recover_memories_from_card_assets(card_asset_paths: dict[str, str]) -> dict[str, int]:
    """Last-resort recovery for old SELF archives that contain images but lost DB/JSON memory rows."""
    unique_files: dict[str, str] = {}
    for key, resolved in card_asset_paths.items():
        if not resolved:
            continue
        path = Path(resolved)
        if path.is_file():
            unique_files[path.name] = str(path)
    if not unique_files:
        return {'recovered_videos': 0, 'recovered_cards': 0}

    grouped: dict[str, list[tuple[str, str, int]]] = {}
    for filename, resolved in unique_files.items():
        vid, cid, index = _card_video_id_from_filename(filename)
        grouped.setdefault(vid, []).append((cid, resolved, index))

    now = time.time()
    recovered_videos = recovered_cards = 0
    with db() as conn:
        conn.execute('PRAGMA foreign_keys=OFF')
        try:
            for group_index, (video_id, cards) in enumerate(sorted(grouped.items())):
                cards.sort(key=lambda x: (x[2], x[0]))
                if not conn.execute('SELECT 1 FROM videos WHERE video_id=?', (video_id,)).fetchone():
                    conn.execute(
                        """INSERT INTO videos
                           (video_id,title,tags_json,filename,duration_sec,width,height,created_at,
                            memory_datetime,memory_datetime_iso,memory_datetime_source,memory_datetime_evidence,memory_datetime_confidence)
                           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                        (video_id, 'Восстановленное воспоминание', '["recovered"]', '', 0.0, 0, 0,
                         now + group_index * 0.001, now + group_index * 0.001,
                         datetime.fromtimestamp(now).astimezone().isoformat(), 'import_recovery',
                         'Recovered from image assets in a SELF profile archive', 'LOW'),
                    )
                    recovered_videos += 1
                total = max(1, len(cards))
                for pos, (card_id, image_path, parsed_index) in enumerate(cards):
                    if conn.execute('SELECT 1 FROM memory_cards WHERE card_id=?', (card_id,)).fetchone():
                        conn.execute('UPDATE memory_cards SET image_path=? WHERE card_id=?', (image_path, card_id))
                        continue
                    idx = parsed_index if parsed_index != 9999 else pos
                    start = (pos / total) * 100.0
                    end = ((pos + 1) / total) * 100.0
                    conn.execute(
                        """INSERT INTO memory_cards
                           (card_id,video_id,segment_index,start_percent,end_percent,start_sec,end_sec,
                            summary,visual_facts_json,audio_context,theses_json,confidence_json,
                            generation_prompt,image_path,embedding_json,created_at)
                           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                        (card_id, video_id, idx, start, end, 0.0, 0.0,
                         'Восстановленный эпизод из сохранённого профиля', '[]', '', '["recovered"]',
                         '{"overall":"LOW"}', '', image_path, '[]', now + pos * 0.001),
                    )
                    recovered_cards += 1
            conn.commit()
        finally:
            conn.execute('PRAGMA foreign_keys=ON')
    return {'recovered_videos': recovered_videos, 'recovered_cards': recovered_cards}

@app.post("/profile/import")
async def import_personal_profile(file: UploadFile = File(...)):
    owner = _authenticated_owner()
    original_name = (file.filename or "profile.selfprofile.zip").strip()
    if not original_name.lower().endswith((".zip", ".selfprofile")):
        raise HTTPException(status_code=400, detail="Select a SELF .selfprofile.zip archive")

    with tempfile.TemporaryDirectory(prefix="self_profile_import_", dir=EXPORT_DIR) as tmp_dir_name:
        tmp_dir = Path(tmp_dir_name)
        archive_path = tmp_dir / "profile.selfprofile.zip"
        total = 0
        with archive_path.open("wb") as out:
            while True:
                chunk = await file.read(1024 * 1024)
                if not chunk:
                    break
                total += len(chunk)
                if total > 8 * 1024 * 1024 * 1024:
                    raise HTTPException(status_code=413, detail="profile archive is too large")
                out.write(chunk)

        try:
            zf = zipfile.ZipFile(archive_path, "r")
        except zipfile.BadZipFile as exc:
            raise HTTPException(status_code=400, detail="invalid SELF profile archive") from exc

        with zf:
            names = set(zf.namelist())
            for info in zf.infolist():
                if not _zip_member_is_safe(info.filename):
                    raise HTTPException(status_code=400, detail="unsafe path in profile archive")

            json_member = _find_profile_member(names, "profile.json")
            db_member = _find_profile_member(names, "profile.sqlite3")
            if not json_member or not db_member:
                raise HTTPException(status_code=400, detail="This archive is not a complete SELF personal profile")
            archive_root = _profile_archive_root(json_member)

            try:
                profile_payload = json.loads(zf.read(json_member).decode("utf-8"))
            except Exception as exc:
                raise HTTPException(status_code=400, detail="profile.json is damaged") from exc
            if str(profile_payload.get("format") or "") != "SELF Cognitive AI Layer Personal Profile":
                raise HTTPException(status_code=400, detail="unsupported profile format")

            portable_db = tmp_dir / "profile.sqlite3"
            _copy_zip_member(zf, db_member, portable_db)

            # Restore visual assets. Accept current layout, a wrapper folder, and old cards/ folders.
            card_asset_paths: dict[str, str] = {}
            restored_cards = 0
            restored_videos = 0
            image_exts = {'.jpg', '.jpeg', '.png', '.webp'}
            video_exts = {'.mp4', '.mov', '.mkv', '.avi', '.webm', '.m4v'}
            seen_card_destinations: set[str] = set()
            seen_video_destinations: set[str] = set()
            for member in names:
                normalized = member.replace("\\", "/")
                if normalized.endswith("/"):
                    continue
                relative = normalized[len(archive_root):] if archive_root and normalized.startswith(archive_root) else normalized
                lower_rel = relative.lower()
                suffix = Path(relative).suffix.lower()
                is_card = (
                    lower_rel.startswith("assets/cards/") or "/assets/cards/" in lower_rel or
                    lower_rel.startswith("cards/") or "/cards/" in lower_rel
                ) and suffix in image_exts
                is_video = (
                    lower_rel.startswith("assets/videos/") or "/assets/videos/" in lower_rel or
                    lower_rel.startswith("videos/") or "/videos/" in lower_rel
                ) and suffix in video_exts
                if is_card:
                    name = Path(relative).name
                    if not name:
                        continue
                    destination = _current_card_dir() / name
                    _copy_zip_member(zf, member, destination)
                    # Map by basename and by all likely portable spellings.
                    card_asset_paths[name] = str(destination)
                    card_asset_paths[relative] = str(destination)
                    card_asset_paths[f"assets/cards/{name}"] = str(destination)
                    if str(destination) not in seen_card_destinations:
                        seen_card_destinations.add(str(destination)); restored_cards += 1
                elif is_video:
                    name = Path(relative).name
                    if not name:
                        continue
                    destination = _current_video_dir() / name
                    _copy_zip_member(zf, member, destination)
                    if str(destination) not in seen_video_destinations:
                        seen_video_destinations.add(str(destination)); restored_videos += 1

            source_db_counts = _source_profile_db_counts(portable_db)
            source_json_counts = _json_profile_counts(profile_payload)
            counts = _merge_portable_profile_db(portable_db, owner, card_asset_paths)
            repair = _repair_profile_from_json(profile_payload, card_asset_paths)

            # If an older/partial archive has images but its metadata tables are empty, recover visible memories.
            source_has_metadata = max(
                source_db_counts.get('videos', 0), source_json_counts.get('videos', 0),
                source_db_counts.get('memory_cards', 0), source_json_counts.get('memory_cards', 0),
            ) > 0
            recovery = {'recovered_videos': 0, 'recovered_cards': 0}
            if restored_cards > 0 and not source_has_metadata:
                recovery = _recover_memories_from_card_assets(card_asset_paths)

            integrity = _import_integrity_counts()
            frontend_state = profile_payload.get("frontend_state") or {}
            if not isinstance(frontend_state, dict):
                frontend_state = {}
            source_counts = profile_payload.get("counts") or {}
            if not isinstance(source_counts, dict):
                source_counts = {}

            expected_units = max(
                int(source_counts.get("experience_units") or 0),
                int(source_db_counts.get('memory_cards', 0)),
                int(source_json_counts.get('memory_cards', 0)),
            )
            expected_memories = max(
                int(source_counts.get("memories") or 0),
                int(source_db_counts.get('videos', 0)),
                int(source_json_counts.get('videos', 0)),
            )
            warnings: list[str] = []
            if expected_units > 0 and restored_cards == 0:
                warnings.append(
                    "The profile contains episode metadata but no card image files were detected. "
                    "The text memory can still be imported, but the visual channel is incomplete."
                )
            elif expected_units > restored_cards:
                warnings.append(
                    f"The profile contains {expected_units} experience units but only {restored_cards} card image files were detected."
                )
            if restored_cards > 0 and not source_has_metadata:
                warnings.append(
                    "This appears to be an older/partial profile archive: images were present but memory rows were missing. "
                    "SELF recovered visible memory episodes from the image assets."
                )

            return {
                "ok": True,
                "source_account": str(profile_payload.get("account") or ""),
                "target_account": owner,
                "schema_version": str(profile_payload.get("schema_version") or ""),
                "import_mode": "merge",
                "imported": {
                    "memories": counts.get("videos", 0) + repair.get("inserted_videos_from_json", 0) + recovery.get("recovered_videos", 0),
                    "experience_units": counts.get("memory_cards", 0) + repair.get("inserted_cards_from_json", 0) + recovery.get("recovered_cards", 0),
                    "corrections": counts.get("correction_events", 0),
                    "chats": counts.get("chat_sessions", 0),
                    "chat_messages": counts.get("chat_messages", 0),
                    "card_images": restored_cards,
                    "source_videos": restored_videos,
                },
                "source_detected": {
                    "memories": expected_memories,
                    "experience_units": expected_units,
                    "card_images": restored_cards,
                    "source_videos": restored_videos,
                    "database": _profile_json_safe(source_db_counts),
                    "json": _profile_json_safe(source_json_counts),
                },
                "account_total": _profile_json_safe(integrity),
                "frontend_state": _profile_json_safe(frontend_state),
                "repair": repair,
                "recovery": recovery,
                "integrity": integrity,
                "source_counts": _profile_json_safe(source_counts),
                "warnings": warnings,
            }



@app.get("/experiment/export")
def experiment_export() -> dict[str, Any]:
    """Research-friendly JSON dump of memories, segmentation, retrieval/accounting and reproducibility metadata."""
    owner = _authenticated_owner()
    with db() as conn:
        videos = [dict(r) for r in conn.execute("SELECT * FROM videos ORDER BY created_at").fetchall()]
        cards = [dict(r) for r in conn.execute("SELECT * FROM memory_cards ORDER BY video_id, segment_index").fetchall()]
    for card in cards:
        for key in list(card):
            if key.endswith("_json"):
                try:
                    card[key[:-5]] = json.loads(card[key] or "null")
                except Exception:
                    pass
    totals = {
        "videos": len(videos),
        "cards": len(cards),
        "memory_tokens": sum(int(c.get("memory_tokens") or 0) for c in cards),
        "embedding_bytes": sum(int(c.get("embedding_bytes") or 0) for c in cards),
        "image_bytes": sum(int(c.get("image_bytes") or 0) for c in cards),
        "memory_bytes_total": sum(int(c.get("memory_bytes_total") or 0) for c in cards),
        "memory_units_normalized": round(sum(float(c.get("memory_units_normalized") or 0) for c in cards), 6),
    }
    return {
        "schema": "SELF-experiment-export-v1",
        "owner": owner,
        "exported_at": time.time(),
        "reproducibility": {
            "prompt_version": PROMPT_VERSION,
            "analysis_models": ANALYSIS_MODELS,
            "embedding_model": EMBED_MODEL,
            "temperature": ANALYSIS_TEMPERATURE,
            "seed": ANALYSIS_SEED,
            "hybrid_alpha_default": HYBRID_ALPHA,
            "memory_routing": "title+tags+image/card semantic names -> top memories -> card search",
            "memory_route_top_k": MEMORY_ROUTE_TOP_K,
        },
        "totals": totals,
        "videos": videos,
        "cards": cards,
    }


@app.get("/experiment/memory-size/{video_id}")
def experiment_memory_size(video_id: str) -> dict[str, Any]:
    with db() as conn:
        rows = conn.execute(
            "SELECT memory_tokens, embedding_bytes, image_bytes, memory_bytes_total, memory_units_normalized FROM memory_cards WHERE video_id=?",
            (video_id,),
        ).fetchall()
    if not rows:
        raise HTTPException(status_code=404, detail="video memory not found")
    return {
        "video_id": video_id,
        "cards": len(rows),
        "memory_tokens": sum(int(r["memory_tokens"] or 0) for r in rows),
        "embedding_bytes": sum(int(r["embedding_bytes"] or 0) for r in rows),
        "image_bytes": sum(int(r["image_bytes"] or 0) for r in rows),
        "memory_bytes_total": sum(int(r["memory_bytes_total"] or 0) for r in rows),
        "memory_units_normalized": round(sum(float(r["memory_units_normalized"] or 0) for r in rows), 6),
    }


def _safe_json_text_list(value: Any) -> list[str]:
    try:
        data = json.loads(value or "[]")
    except Exception:
        return []
    if not isinstance(data, list):
        return []
    return [str(x).strip() for x in data if str(x).strip()]


def _current_db_signature() -> tuple[Any, ...]:
    """
    Cheap MEMORY-only cache signature.

    Chat messages live in the same SQLite file, so filesystem mtime would
    invalidate the routing cache on every chat turn. Instead we watch only
    compact memory/video aggregates; normal chat writes do not rebuild the
    semantic routing index.
    """
    path = _owner_db_path(_current_owner.get().strip())
    try:
        with db() as conn:
            card_sig = conn.execute(
                """
                SELECT COUNT(*) AS n,
                       COALESCE(MAX(created_at), 0) AS newest,
                       COALESCE(SUM(
                           LENGTH(card_id) + LENGTH(summary) + LENGTH(user_description) +
                           LENGTH(action) + LENGTH(entities_json) + LENGTH(embedding_json)
                       ), 0) AS semantic_size
                FROM memory_cards
                """
            ).fetchone()
            video_sig = conn.execute(
                """
                SELECT COUNT(*) AS n,
                       COALESCE(MAX(created_at), 0) AS newest,
                       COALESCE(SUM(LENGTH(video_id) + LENGTH(title) + LENGTH(tags_json)), 0) AS semantic_size
                FROM videos
                """
            ).fetchone()
        return (
            str(path),
            int(card_sig["n"]), float(card_sig["newest"]), int(card_sig["semantic_size"]),
            int(video_sig["n"]), float(video_sig["newest"]), int(video_sig["semantic_size"]),
        )
    except Exception:
        return (str(path), 0, 0.0, 0, 0, 0.0, 0)


def _build_memory_route_index() -> list[dict[str, Any]]:
    """
    Build one lightweight semantic header per stored memory/video.

    The dense vector is the mean of already-stored card embeddings, so this
    step uses NO extra Gemini/API embedding calls. Title/tags/summary text is
    retained for BM25 lexical-semantic routing. This makes routing much faster
    than scanning every full Experience Unit for every question.
    """
    signature = _current_db_signature()
    cache_key = signature[0]
    cached = _memory_route_cache.get(cache_key)
    if cached and cached.get("signature") == signature:
        return cached["items"]

    with db() as conn:
        videos = conn.execute(
            """
            SELECT video_id, title, tags_json, created_at,
                   memory_type, relation_type
            FROM videos
            ORDER BY created_at DESC
            """
        ).fetchall()
        cards = conn.execute(
            """
            SELECT video_id, summary, user_description, action, entities_json,
                   embedding_json
            FROM memory_cards
            ORDER BY video_id, segment_index
            """
        ).fetchall()

    grouped: dict[str, list[Any]] = {}
    for row in cards:
        grouped.setdefault(str(row["video_id"]), []).append(row)

    items: list[dict[str, Any]] = []
    for video in videos:
        vid = str(video["video_id"])
        card_rows = grouped.get(vid, [])
        tags = _safe_json_text_list(video["tags_json"])
        summaries: list[str] = []
        actions: list[str] = []
        entities: list[str] = []
        vectors: list[np.ndarray] = []

        for row in card_rows:
            user_desc = str(row["user_description"] or "").strip()
            summary = str(row["summary"] or "").strip()
            # user_description is a stronger user-provided semantic name when present.
            semantic_name = user_desc or summary
            if semantic_name:
                summaries.append(semantic_name)
            action = str(row["action"] or "").strip()
            if action:
                actions.append(action)
            entities.extend(_safe_json_text_list(row["entities_json"]))
            try:
                vec = np.asarray(json.loads(row["embedding_json"] or "[]"), dtype=np.float32)
                if vec.size:
                    vectors.append(vec)
            except Exception:
                pass

        centroid: list[float] = []
        if vectors:
            # Keep only the dominant embedding dimension in case an old profile
            # contains cards created by a previous embedding model.
            dims: dict[int, int] = {}
            for vec in vectors:
                dims[int(vec.size)] = dims.get(int(vec.size), 0) + 1
            dominant_dim = max(dims, key=dims.get)
            compatible = [vec for vec in vectors if int(vec.size) == dominant_dim]
            centroid_arr = np.mean(np.stack(compatible, axis=0), axis=0)
            norm = float(np.linalg.norm(centroid_arr))
            if norm > 1e-12:
                centroid_arr = centroid_arr / norm
            centroid = centroid_arr.astype(np.float32).tolist()

        # "Image names" in SELF are semantic card summaries/user descriptions;
        # opaque filenames such as CARD-07.jpg carry no useful meaning.
        route_text = "\n".join([
            f"Memory title: {str(video['title'] or '').strip()}",
            "Tags: " + "; ".join(tags),
            "Generated image/card semantic names: " + " | ".join(summaries[:30]),
            "Actions: " + " | ".join(actions[:30]),
            "Entities: " + "; ".join(entities[:50]),
        ]).strip()

        items.append({
            "video_id": vid,
            "title": str(video["title"] or ""),
            "tags": tags,
            "route_text": route_text,
            "centroid": centroid,
            "memory_type": str(video["memory_type"] or "experience"),
            "relation_type": str(video["relation_type"] or ""),
        })

    _memory_route_cache[cache_key] = {"signature": signature, "items": items}
    return items


def _route_relevant_memories(question: str, query_vector: list[float]) -> list[dict[str, Any]]:
    """
    Stage 1 of hierarchical retrieval.

    Rank whole memories using:
      - semantic centroid of their stored card embeddings (meaning), and
      - BM25 over memory title + tags + semantic card/image names.

    Only the selected video_ids continue to the expensive card-level stage.
    """
    memories = _build_memory_route_index()
    if not memories:
        return []

    docs = [m["route_text"] for m in memories]
    sparse = _bm25_scores(question, docs)
    ranked: list[dict[str, Any]] = []
    for idx, memory in enumerate(memories):
        centroid = memory.get("centroid") or []
        dense = cosine_similarity(query_vector, centroid) if centroid else 0.0
        sparse_score = float(sparse[idx]) if idx < len(sparse) else 0.0
        score = MEMORY_ROUTE_DENSE_WEIGHT * dense + MEMORY_ROUTE_SPARSE_WEIGHT * sparse_score
        ranked.append({
            **memory,
            "route_score": score,
            "route_dense_score": dense,
            "route_sparse_score": sparse_score,
        })

    ranked.sort(key=lambda x: x["route_score"], reverse=True)
    k = MEMORY_ROUTE_TOP_K
    if ranked and ranked[0]["route_score"] < MEMORY_ROUTE_WEAK_SCORE:
        # Soft fallback: widen only to a few more candidate memories, never to all cards.
        k = MEMORY_ROUTE_EXPAND_K
    return ranked[: min(k, len(ranked))]


def _fetch_cards_for_routed_memories(selected: list[dict[str, Any]], *, include_video_meta: bool = False):
    if not selected:
        return []
    ids = [str(x["video_id"]) for x in selected]
    placeholders = ",".join("?" for _ in ids)
    with db() as conn:
        if include_video_meta:
            return conn.execute(
                f"""
                SELECT
                    c.card_id, c.video_id, c.segment_index, c.start_percent, c.end_percent,
                    c.start_sec, c.end_sec, c.summary, c.user_description, c.episode_source, c.context, c.situation, c.before_state,
                    c.decision, c.decision_source, c.action, c.outcome, c.after_state,
                    c.goals_json, c.constraints_json, c.uncertainties_json,
                    c.visual_facts_json, c.audio_context, c.theses_json, c.confidence_json,
                    c.entities_json, c.causal_links_json, c.previous_card_id, c.next_card_id,
                    c.image_path, c.embedding_json,
                    v.title AS video_title, v.created_at AS video_uploaded_at,
                    CASE WHEN v.memory_datetime > 0 THEN v.memory_datetime ELSE v.created_at END AS video_memory_datetime,
                    v.memory_datetime_iso, v.memory_datetime_source, v.memory_datetime_evidence, v.memory_datetime_confidence,
                    v.memory_type, v.relation_type, v.correction_of_json,
                    v.correction_trigger, v.correction_summary
                FROM memory_cards c
                JOIN videos v ON v.video_id = c.video_id
                WHERE c.video_id IN ({placeholders})
                """,
                ids,
            ).fetchall()
        return conn.execute(
            f"""
            SELECT
                card_id, video_id, segment_index, start_percent, end_percent,
                start_sec, end_sec, summary, user_description, episode_source, context, situation, before_state,
                decision, decision_source, action, outcome, after_state,
                goals_json, constraints_json, uncertainties_json,
                visual_facts_json, audio_context, theses_json, confidence_json,
                entities_json, causal_links_json, previous_card_id, next_card_id,
                image_path, embedding_json
            FROM memory_cards
            WHERE video_id IN ({placeholders})
            """,
            ids,
        ).fetchall()


def _route_public_payload(selected: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "video_id": x["video_id"],
            "title": x["title"],
            "tags": x["tags"],
            "semantic_route_score": round(float(x["route_score"]), 6),
            "dense_score": round(float(x["route_dense_score"]), 6),
            "tag_title_score": round(float(x["route_sparse_score"]), 6),
        }
        for x in selected
    ]


@app.post("/ask")
def ask_memory(req: AskRequest) -> dict[str, Any]:
    question = req.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="question is empty")

    # One query embedding only. Stage 1 routes to a few relevant memories;
    # Stage 2 searches detailed cards only inside those memories.
    query_vector = embed_text(question)
    selected_memories = _route_relevant_memories(question, query_vector)
    if not selected_memories:
        raise HTTPException(status_code=404, detail="No encoded memories yet.")

    rows = _fetch_cards_for_routed_memories(selected_memories, include_video_meta=False)
    if not rows:
        raise HTTPException(status_code=404, detail="No cards in selected memories.")

    mode = (req.retrieval_mode or "hybrid").strip().lower()
    if mode not in {"dense", "hybrid"}:
        mode = "hybrid"
    alpha = max(0.0, min(1.0, float(req.alpha)))

    sparse_docs = [
        " ".join([
            str(row["summary"] or ""), str(row["user_description"] or ""),
            str(row["situation"] or ""), str(row["action"] or ""),
            str(row["visual_facts_json"] or ""), str(row["audio_context"] or ""),
            str(row["entities_json"] or ""),
        ])
        for row in rows
    ]
    sparse_scores = _bm25_scores(question, sparse_docs) if mode == "hybrid" else [0.0] * len(rows)
    route_scores = {str(x["video_id"]): float(x["route_score"]) for x in selected_memories}
    scored: list[dict[str, Any]] = []

    for row_idx, row in enumerate(rows):
        try:
            vector = json.loads(row["embedding_json"] or "[]")
            dense_score = cosine_similarity(query_vector, vector)
        except Exception:
            continue
        sparse_score = sparse_scores[row_idx]
        card_score = dense_score if mode == "dense" else alpha * dense_score + (1.0 - alpha) * sparse_score
        # A small parent-memory bonus stabilizes retrieval when many cards are locally similar.
        parent_score = route_scores.get(str(row["video_id"]), 0.0)
        score = 0.82 * card_score + 0.18 * parent_score
        scored.append({
            "score": score,
            "card_score": card_score,
            "memory_route_score": parent_score,
            "dense_score": dense_score,
            "sparse_score": sparse_score,
            "retrieval_mode": mode,
            "matched_fields": [
                name for name, field_text in {
                    "summary": row["summary"], "user_description": row["user_description"],
                    "situation": row["situation"], "action": row["action"],
                    "visual_facts": row["visual_facts_json"], "audio_context": row["audio_context"],
                    "entities": row["entities_json"],
                }.items()
                if any(tok in str(field_text or "").lower() for tok in _tokenize_sparse(question))
            ],
            "card_id": row["card_id"], "video_id": row["video_id"],
            "segment_index": row["segment_index"], "start_percent": row["start_percent"],
            "end_percent": row["end_percent"], "start_sec": row["start_sec"], "end_sec": row["end_sec"],
            "summary": row["summary"], "user_description": row["user_description"] or "",
            "episode_source": row["episode_source"] or "generated", "context": row["context"],
            "situation": row["situation"], "before_state": row["before_state"],
            "decision": row["decision"], "decision_source": row["decision_source"],
            "action": row["action"], "outcome": row["outcome"], "after_state": row["after_state"],
            "goals": json.loads(row["goals_json"] or "[]"),
            "constraints": json.loads(row["constraints_json"] or "[]"),
            "uncertainties": json.loads(row["uncertainties_json"] or "[]"),
            "visual_facts": json.loads(row["visual_facts_json"] or "[]"),
            "audio_context": row["audio_context"], "theses": json.loads(row["theses_json"] or "[]"),
            "confidence": json.loads(row["confidence_json"] or "{}"),
            "entities": json.loads(row["entities_json"] or "[]"),
            "causal_links": json.loads(row["causal_links_json"] or "[]"),
            "previous_card_id": row["previous_card_id"], "next_card_id": row["next_card_id"],
            "image_path": row["image_path"], "image_role": "experience_memory_content",
        })

    scored.sort(key=lambda item: item["score"], reverse=True)
    top = scored[: max(1, min(req.top_k, 20))]
    retrieved_context = json.dumps(top, ensure_ascii=False, indent=2)
    route_payload = _route_public_payload(selected_memories)

    answer_prompt = f"""
You are answering a question from SELF's multimodal episodic Experience Memory.

Question:
{question}

SELF first routed the question to these semantically relevant memories using
memory title + tags + generated-card/image semantic names:
{json.dumps(route_payload, ensure_ascii=False, indent=2)}

Detailed card search was performed ONLY inside those memories.
Retrieved Experience Units:
{retrieved_context}

Evidence policy:
- use the whole Experience Unit: image + user_description + context + situation + state transition + decision + action + outcome;
- when user_description is present, prefer it over the generated summary for episode meaning;
- generated memory images are meaningful memory content, but verified source fields prevail on conflict;
- decision_source='inferred_from_action' is inference, not direct ground truth;
- reconstruct temporal experience as context -> situation -> before_state -> decision -> action -> outcome -> after_state;
- use causal_links only when explicitly stored; never invent causality;
- use previous_card_id / next_card_id only as temporal links;
- distinguish remembered evidence from inference;
- do not invent unsupported events, motives or facts;
- if memory is insufficient, say so clearly.
"""

    multimodal_contents = memory_answer_contents(answer_prompt, top, max_images=5)
    response = gemini_generate_with_fallback(contents=multimodal_contents, label="multimodal memory answer")
    images_used = sum(1 for item in top[:5] if Path(str(item.get("image_path") or "")).exists())
    return {
        "answer": response.text or "",
        "retrieved": top,
        "selected_memories": route_payload,
        "retrieval_strategy": "hierarchical_title_tags_image_semantics_then_cards",
        "candidate_memory_count": len(selected_memories),
        "candidate_card_count": len(rows),
        "multimodal_images_used": images_used,
        "image_policy": "memory content; verified source fields prevail on conflict",
    }


def _retrieve_memory_units(question: str, top_k: int = 8) -> list[dict[str, Any]]:
    """Fast hierarchical semantic retrieval used by SELF CHAT and correction flows."""
    query_vector = embed_text(question)
    selected_memories = _route_relevant_memories(question, query_vector)
    if not selected_memories:
        return []
    rows = _fetch_cards_for_routed_memories(selected_memories, include_video_meta=True)
    if not rows:
        return []

    sparse_docs = [
        " ".join([
            str(r["summary"] or ""), str(r["user_description"] or ""),
            str(r["situation"] or ""), str(r["action"] or ""),
            str(r["visual_facts_json"] or ""), str(r["audio_context"] or ""),
            str(r["entities_json"] or ""),
        ])
        for r in rows
    ]
    sparse_scores = _bm25_scores(question, sparse_docs)
    route_scores = {str(x["video_id"]): float(x["route_score"]) for x in selected_memories}
    scored: list[dict[str, Any]] = []
    for row_idx, row in enumerate(rows):
        try:
            vector = json.loads(row["embedding_json"] or "[]")
            dense_score = cosine_similarity(query_vector, vector)
            sparse_score = sparse_scores[row_idx]
            card_score = HYBRID_ALPHA * dense_score + (1.0 - HYBRID_ALPHA) * sparse_score
            parent_score = route_scores.get(str(row["video_id"]), 0.0)
            score = 0.82 * card_score + 0.18 * parent_score
        except Exception:
            continue
        item = {
            "score": score, "card_score": card_score, "memory_route_score": parent_score,
            "dense_score": dense_score, "sparse_score": sparse_score, "retrieval_mode": "hierarchical_hybrid",
            "card_id": row["card_id"], "video_id": row["video_id"], "video_title": row["video_title"],
            "video_uploaded_at": row["video_uploaded_at"], "video_memory_datetime": row["video_memory_datetime"],
            "video_memory_datetime_iso": row["memory_datetime_iso"] or "",
            "video_memory_datetime_source": row["memory_datetime_source"] or "upload",
            "video_memory_datetime_evidence": row["memory_datetime_evidence"] or "",
            "video_memory_datetime_confidence": row["memory_datetime_confidence"] or "",
            "segment_index": row["segment_index"], "start_percent": row["start_percent"],
            "end_percent": row["end_percent"], "start_sec": row["start_sec"], "end_sec": row["end_sec"],
            "summary": row["summary"], "user_description": row["user_description"] or "",
            "episode_source": row["episode_source"] or "generated", "context": row["context"],
            "situation": row["situation"], "before_state": row["before_state"],
            "decision": row["decision"], "decision_source": row["decision_source"],
            "action": row["action"], "outcome": row["outcome"], "after_state": row["after_state"],
            "goals": json.loads(row["goals_json"] or "[]"),
            "constraints": json.loads(row["constraints_json"] or "[]"),
            "uncertainties": json.loads(row["uncertainties_json"] or "[]"),
            "visual_facts": json.loads(row["visual_facts_json"] or "[]"),
            "audio_context": row["audio_context"], "theses": json.loads(row["theses_json"] or "[]"),
            "confidence": json.loads(row["confidence_json"] or "{}"),
            "entities": json.loads(row["entities_json"] or "[]"),
            "causal_links": json.loads(row["causal_links_json"] or "[]"),
            "previous_card_id": row["previous_card_id"], "next_card_id": row["next_card_id"],
            "image_path": row["image_path"], "image_role": "experience_memory_content",
            "memory_type": row["memory_type"] or "experience", "relation_type": row["relation_type"] or "",
            "corrects_card_ids": json.loads(row["correction_of_json"] or "[]"),
            "correction_trigger": row["correction_trigger"] or "", "correction_summary": row["correction_summary"] or "",
        }
        scored.append(item)
    scored.sort(key=lambda x: x["score"], reverse=True)
    return scored[:max(1, min(int(top_k or 8), 20))]



def _normalize_chat_owner(value: str) -> str:
    # Never trust a client-supplied owner. The authenticated session is authoritative.
    owner = _current_owner.get().strip()
    if owner:
        return owner[:120]
    return (value or "public").strip()[:120] or "public"


def _chat_title_from_message(message: str) -> str:
    clean = re.sub(r"\s+", " ", (message or "").strip())
    if not clean:
        return "Новый чат"
    return clean[:58] + ("…" if len(clean) > 58 else "")


def _ensure_chat_session(chat_id: str, owner: str, first_message: str = "") -> tuple[str, str]:
    owner = _normalize_chat_owner(owner)
    chat_id = (chat_id or "").strip()
    now = time.time()
    with db() as conn:
        if chat_id:
            row = conn.execute(
                "SELECT chat_id, title FROM chat_sessions WHERE chat_id=? AND owner=?",
                (chat_id, owner),
            ).fetchone()
            if row:
                return str(row["chat_id"]), str(row["title"] or "Новый чат")
        chat_id = f"CHAT-{uuid.uuid4().hex}"
        title = _chat_title_from_message(first_message)
        conn.execute(
            "INSERT INTO chat_sessions(chat_id,owner,title,created_at,updated_at) VALUES(?,?,?,?,?)",
            (chat_id, owner, title, now, now),
        )
    return chat_id, title


def _append_chat_message(chat_id: str, role: str, content: str, meta: dict[str, Any] | None = None) -> str:
    role = (role or "assistant").strip().lower()
    if role not in {"user", "assistant", "system"}:
        role = "assistant"
    content = (content or "").strip()
    if not content:
        return ""
    message_id = f"MSG-{uuid.uuid4().hex}"
    now = time.time()
    with db() as conn:
        conn.execute(
            "INSERT INTO chat_messages(message_id,chat_id,role,content,meta_json,created_at) VALUES(?,?,?,?,?,?)",
            (message_id, chat_id, role, content[:20000], json.dumps(meta or {}, ensure_ascii=False), now),
        )
        conn.execute("UPDATE chat_sessions SET updated_at=? WHERE chat_id=?", (now, chat_id))
    return message_id


def _load_chat_messages(chat_id: str, owner: str, limit: int = 500) -> list[dict[str, Any]]:
    owner = _normalize_chat_owner(owner)
    limit = max(1, min(int(limit or 500), 1000))
    with db() as conn:
        session = conn.execute(
            "SELECT chat_id FROM chat_sessions WHERE chat_id=? AND owner=?", (chat_id, owner)
        ).fetchone()
        if not session:
            return []
        rows = conn.execute(
            "SELECT message_id,role,content,meta_json,created_at FROM chat_messages WHERE chat_id=? ORDER BY created_at ASC LIMIT ?",
            (chat_id, limit),
        ).fetchall()
    result: list[dict[str, Any]] = []
    for row in rows:
        try:
            meta = json.loads(row["meta_json"] or "{}")
        except Exception:
            meta = {}
        result.append({
            "message_id": row["message_id"],
            "role": row["role"],
            "content": row["content"],
            "meta": meta,
            "created_at": row["created_at"],
        })
    return result


def _saved_chat_history(chat_id: str, owner: str) -> list[dict[str, str]]:
    messages = _load_chat_messages(chat_id, owner, limit=120)
    result: list[dict[str, str]] = []
    for item in messages[-24:]:
        role = str(item.get("role") or "").lower()
        if role not in {"user", "assistant"}:
            continue
        content = str(item.get("content") or "").strip()
        if content:
            result.append({"role": role, "content": content[:6000]})
    return result[-12:]


@app.get("/chats")
def list_chats(owner: str = "public") -> dict[str, Any]:
    owner = _normalize_chat_owner(owner)
    with db() as conn:
        rows = conn.execute(
            """
            SELECT s.chat_id,s.title,s.created_at,s.updated_at,COUNT(m.message_id) AS message_count
            FROM chat_sessions s
            LEFT JOIN chat_messages m ON m.chat_id=s.chat_id
            WHERE s.owner=?
            GROUP BY s.chat_id
            ORDER BY s.updated_at DESC
            LIMIT 200
            """,
            (owner,),
        ).fetchall()
    return {"chats": [dict(row) for row in rows]}


@app.post("/chats")
def create_chat(req: ChatSessionCreate) -> dict[str, Any]:
    owner = _normalize_chat_owner(req.owner)
    chat_id, title = _ensure_chat_session("", owner, req.title or "")
    if req.title.strip():
        title = req.title.strip()[:120]
        with db() as conn:
            conn.execute("UPDATE chat_sessions SET title=? WHERE chat_id=?", (title, chat_id))
    return {"chat_id": chat_id, "title": title, "owner": owner}


@app.get("/chats/{chat_id}")
def get_chat(chat_id: str, owner: str = "public") -> dict[str, Any]:
    owner = _normalize_chat_owner(owner)
    with db() as conn:
        row = conn.execute(
            "SELECT chat_id,owner,title,created_at,updated_at FROM chat_sessions WHERE chat_id=? AND owner=?",
            (chat_id, owner),
        ).fetchone()
    if not row:
        raise HTTPException(status_code=404, detail="chat not found")
    return {"chat": dict(row), "messages": _load_chat_messages(chat_id, owner)}


@app.patch("/chats/{chat_id}")
def rename_chat(chat_id: str, req: ChatTitleUpdate) -> dict[str, Any]:
    owner = _normalize_chat_owner(req.owner)
    title = re.sub(r"\s+", " ", req.title.strip())[:120] or "Новый чат"
    with db() as conn:
        cur = conn.execute(
            "UPDATE chat_sessions SET title=?,updated_at=? WHERE chat_id=? AND owner=?",
            (title, time.time(), chat_id, owner),
        )
        if cur.rowcount <= 0:
            raise HTTPException(status_code=404, detail="chat not found")
    return {"chat_id": chat_id, "title": title}


@app.delete("/chats/{chat_id}")
def delete_chat(chat_id: str, owner: str = "public") -> dict[str, Any]:
    owner = _normalize_chat_owner(owner)
    with db() as conn:
        row = conn.execute(
            "SELECT chat_id FROM chat_sessions WHERE chat_id=? AND owner=?", (chat_id, owner)
        ).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="chat not found")
        conn.execute("DELETE FROM chat_messages WHERE chat_id=?", (chat_id,))
        conn.execute("DELETE FROM chat_sessions WHERE chat_id=? AND owner=?", (chat_id, owner))
    return {"deleted": True, "chat_id": chat_id}


@app.post("/chats/{chat_id}/messages")
def append_chat_message(chat_id: str, req: ChatMessageAppend) -> dict[str, Any]:
    owner = _normalize_chat_owner(req.owner)
    with db() as conn:
        row = conn.execute(
            "SELECT chat_id FROM chat_sessions WHERE chat_id=? AND owner=?", (chat_id, owner)
        ).fetchone()
    if not row:
        raise HTTPException(status_code=404, detail="chat not found")
    message_id = _append_chat_message(chat_id, req.role, req.content, req.meta)
    return {"message_id": message_id, "chat_id": chat_id}


def _history_payload(history: list[ChatHistoryItem]) -> list[dict[str, str]]:
    result: list[dict[str, str]] = []
    for item in history[-12:]:
        role = str(item.role or "").strip().lower()
        if role not in {"user", "assistant"}:
            continue
        content = str(item.content or "").strip()
        if content:
            result.append({"role": role, "content": content[:6000]})
    return result


@app.post("/self-chat")
def self_chat(req: SelfChatRequest) -> dict[str, Any]:
    message = req.message.strip()
    if not message:
        raise HTTPException(status_code=400, detail="message is empty")

    owner = _normalize_chat_owner(req.owner)
    chat_id, chat_title = _ensure_chat_session(req.chat_id, owner, message)
    saved_history = _saved_chat_history(chat_id, owner)
    history_payload = saved_history if saved_history else _history_payload(req.history)

    top = _retrieve_memory_units(message, req.top_k)
    if not top:
        answer = "У меня пока недостаточно сохранённого опыта, чтобы уверенно ответить как этот человек."
        correction = {"needed": False, "confidence": 0.0, "relation_suggestion": "none", "related_card_ids": []}
        _append_chat_message(chat_id, "user", message)
        _append_chat_message(chat_id, "assistant", answer, {"correction": correction, "retrieved_count": 0})
        return {
            "answer": answer,
            "retrieved": [],
            "correction": correction,
            "chat_id": chat_id,
            "chat_title": chat_title,
        }

    prompt = f"""
You are SELF: a digital behavioral twin that answers in FIRST PERSON using the person's stored multimodal Experience Memory.

Current user message:
{message}

Recent dialogue:
{json.dumps(history_payload, ensure_ascii=False, indent=2)}

Retrieved Experience Units:
{json.dumps(top, ensure_ascii=False, indent=2)}

Return ONLY valid JSON with this exact top-level structure:
{{
  "answer": "first-person answer in the language of the user",
  "correction": {{
    "needed": false,
    "confidence": 0.0,
    "contradiction_summary": "",
    "user_claim": "",
    "relation_suggestion": "none",
    "related_card_ids": [],
    "reason": ""
  }}
}}

Behavior rules:
- Base personal claims on retrieved Experience Units; do not invent biography, motives, decisions or preferences.
- If an Experience Unit has user_description, treat it as the user's explicit description of that episode and give it priority over the generated summary when interpreting the episode.
- Generated memory images are meaningful memory content, but source-grounded visual/audio/text fields prevail on conflict.
- Later correction_experience memories are additional evidence, not destructive replacements of old memories.
- relation_type='correction' means a later experience intentionally corrects/refines an earlier interpretation.
- relation_type='exception' means a one-off or conditional exception; it must NOT replace the general pattern.
- If evidence is insufficient, say so naturally in first person.

CORRECTION DETECTION is conservative:
Set correction.needed=true ONLY when the CURRENT user message explicitly indicates that SELF's current understanding / a prior SELF answer / a retrieved memory-derived behavior is wrong, or explicitly gives an actual choice/action that conflicts with what SELF just assumed.
Examples that can qualify: "нет, я на самом деле выбрал B", "это неправильно, я обычно делаю иначе", "ты ошибся — я сделал ...".
Do NOT trigger for a normal new fact, a hypothetical question, vague disagreement, jokes, or a mere nuance that does not contradict the memory model.
- relation_suggestion='exception' if the user clearly says this was a one-off / special case / "обычно A, но тогда B".
- relation_suggestion='correction' if the user says the stored/general pattern itself is wrong or should be updated.
- if uncertain, needed=false.
- related_card_ids must contain only card_id values present in Retrieved Experience Units and only those genuinely implicated (max 5).
- correction proposal must never silently modify memory. The UI will ask the user for confirmation and then request a new video.
"""

    response = gemini_generate_with_fallback(
        contents=memory_answer_contents(prompt, top, max_images=5),
        label="SELF chat with correction detection",
        response_json=True,
    )
    try:
        payload = json.loads(strip_json_fence(response.text or "{}"))
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Invalid SELF chat JSON: {exc}") from exc

    answer = str(payload.get("answer") or "").strip()
    corr = payload.get("correction") if isinstance(payload.get("correction"), dict) else {}
    allowed_ids = {str(item["card_id"]) for item in top}
    related = [str(x) for x in (corr.get("related_card_ids") or []) if str(x) in allowed_ids][:5]
    relation = str(corr.get("relation_suggestion") or "none").strip().lower()
    if relation not in {"correction", "exception", "none"}:
        relation = "none"
    try:
        confidence = max(0.0, min(float(corr.get("confidence") or 0.0), 1.0))
    except Exception:
        confidence = 0.0
    needed = bool(corr.get("needed")) and confidence >= 0.62 and relation in {"correction", "exception"} and bool(related)
    correction = {
        "needed": needed,
        "confidence": confidence,
        "contradiction_summary": str(corr.get("contradiction_summary") or "").strip()[:1200] if needed else "",
        "user_claim": str(corr.get("user_claim") or "").strip()[:1200] if needed else "",
        "relation_suggestion": relation if needed else "none",
        "related_card_ids": related if needed else [],
        "reason": str(corr.get("reason") or "").strip()[:1200] if needed else "",
    }
    _append_chat_message(chat_id, "user", message)
    _append_chat_message(
        chat_id,
        "assistant",
        answer,
        {
            "correction": correction,
            "retrieved_count": len(top),
            "retrieved_card_ids": [str(item.get("card_id") or "") for item in top[:8]],
        },
    )
    return {
        "answer": answer,
        "retrieved": top,
        "correction": correction,
        "chat_id": chat_id,
        "chat_title": chat_title,
    }


@app.post("/memory-correction/script")
def build_memory_correction_script(req: CorrectionScriptRequest) -> dict[str, Any]:
    message = req.message.strip()
    relation_type = (req.relation_type or "correction").strip().lower()
    if relation_type not in {"correction", "exception"}:
        relation_type = "correction"

    ids = [str(x).strip() for x in req.related_card_ids if str(x).strip()][:5]
    related: list[dict[str, Any]] = []
    if ids:
        marks = ",".join("?" for _ in ids)
        with db() as conn:
            rows = conn.execute(
                f"""
                SELECT c.card_id, c.video_id, c.segment_index, c.summary, c.user_description, c.episode_source, c.context, c.situation,
                       c.before_state, c.decision, c.decision_source, c.action, c.outcome,
                       c.after_state, c.goals_json, c.constraints_json, c.visual_facts_json,
                       c.audio_context, c.entities_json, c.image_path, v.title AS video_title
                FROM memory_cards c JOIN videos v ON v.video_id=c.video_id
                WHERE c.card_id IN ({marks})
                """,
                ids,
            ).fetchall()
        for row in rows:
            related.append({
                "card_id": row["card_id"], "video_id": row["video_id"], "video_title": row["video_title"],
                "segment_index": row["segment_index"], "summary": row["summary"], "user_description": row["user_description"] or "", "episode_source": row["episode_source"] or "generated", "context": row["context"],
                "situation": row["situation"], "before_state": row["before_state"], "decision": row["decision"],
                "decision_source": row["decision_source"], "action": row["action"], "outcome": row["outcome"],
                "after_state": row["after_state"], "goals": json.loads(row["goals_json"] or "[]"),
                "constraints": json.loads(row["constraints_json"] or "[]"),
                "visual_facts": json.loads(row["visual_facts_json"] or "[]"), "audio_context": row["audio_context"],
                "entities": json.loads(row["entities_json"] or "[]"), "image_path": row["image_path"],
            })

    prompt = f"""
Create a short corrective VIDEO RECORDING SCRIPT for SELF's personal Experience Memory.
The video must provide new first-person evidence that can refine the memory without deleting the old experience.

User correction/claim:
{message}

Contradiction summary:
{req.contradiction_summary}

Relation type: {relation_type}
- correction = the prior interpretation/pattern should be refined or corrected.
- exception = capture a special condition/case without replacing the general pattern.

Related stored Experience Units:
{json.dumps(related, ensure_ascii=False, indent=2)}

Recent dialogue:
{json.dumps(_history_payload(req.history), ensure_ascii=False, indent=2)}

Return ONLY JSON:
{{
  "title": "short Russian title",
  "goal": "what this recording must clarify",
  "duration_sec": 45,
  "intro": "one-sentence instruction to the user",
  "scenes": [
    {{"step": 1, "title": "Контекст", "instruction": "...", "purpose": "..."}},
    {{"step": 2, "title": "Решение", "instruction": "...", "purpose": "..."}},
    {{"step": 3, "title": "Причина", "instruction": "...", "purpose": "..."}},
    {{"step": 4, "title": "Условия", "instruction": "...", "purpose": "..."}},
    {{"step": 5, "title": "Пример", "instruction": "...", "purpose": "..."}}
  ],
  "recording_tips": ["...", "..."]
}}

Rules:
- Do not invent what the person chose, felt, knew or preferred beyond the user's correction and stored evidence.
- The script should ASK the user to demonstrate or explain the missing evidence.
- Prefer an actual/reenacted situation when practical; otherwise a direct camera explanation is acceptable.
- Make the decision point, reason, context and boundary conditions explicit.
- For an exception, explicitly capture what made this case different from the normal pattern.
- Keep it easy to record on a phone, ideally 30-90 seconds.
"""
    response = gemini_generate_with_fallback(contents=prompt, label="memory correction video script", response_json=True)
    try:
        script = json.loads(strip_json_fence(response.text or "{}"))
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Invalid correction script JSON: {exc}") from exc

    return {
        "relation_type": relation_type,
        "related_card_ids": ids,
        "trigger_message": message,
        "contradiction_summary": req.contradiction_summary.strip()[:2000],
        "script": script,
        "storage_policy": "new correction_experience; old Experience Units remain unchanged",
    }


@app.get("/memory")
def list_memory() -> dict[str, Any]:
    with db() as conn:
        rows = conn.execute(
            """
            SELECT
                v.video_id,
                v.title,
                v.tags_json,
                v.filename,
                v.duration_sec,
                v.created_at,
                v.memory_datetime,
                v.memory_datetime_iso,
                v.memory_datetime_source,
                v.memory_datetime_evidence,
                v.memory_datetime_confidence,
                v.memory_type,
                v.relation_type,
                v.correction_of_json,
                v.correction_summary,
                COUNT(c.card_id) AS card_count,
                (
                    SELECT mc.image_path
                    FROM memory_cards mc
                    WHERE mc.video_id = v.video_id
                    ORDER BY mc.segment_index ASC
                    LIMIT 1
                ) AS cover_path
            FROM videos v
            LEFT JOIN memory_cards c
                ON c.video_id = v.video_id
            GROUP BY v.video_id
            ORDER BY v.created_at DESC
            """
        ).fetchall()

    videos = []
    for row in rows:
        item = dict(row)
        cover_path = item.pop("cover_path", None)
        try:
            item["tags"] = json.loads(item.pop("tags_json", "[]") or "[]")
        except Exception:
            item["tags"] = []
        try:
            item["corrects_card_ids"] = json.loads(item.pop("correction_of_json", "[]") or "[]")
        except Exception:
            item["corrects_card_ids"] = []
        item["cover_image_url"] = (
            _protected_card_url(cover_path) if cover_path else ""
        )
        videos.append(item)

    return {"videos": videos}


@app.get("/memory/{video_id}")
def get_video_memory(video_id: str) -> dict[str, Any]:
    with db() as conn:
        video = conn.execute(
            "SELECT * FROM videos WHERE video_id = ?", (video_id,)
        ).fetchone()
        cards = conn.execute(
            """
            SELECT
                card_id, segment_index, start_percent, end_percent, start_sec, end_sec,
                summary, user_description, episode_source, context, situation, before_state, decision, decision_source,
                action, outcome, after_state, goals_json, constraints_json, uncertainties_json,
                visual_facts_json, audio_context, theses_json, confidence_json, entities_json,
                causal_links_json, previous_card_id, next_card_id, image_path, created_at
            FROM memory_cards
            WHERE video_id = ?
            ORDER BY segment_index
            """,
            (video_id,),
        ).fetchall()

    if not video:
        raise HTTPException(status_code=404, detail="video not found")

    decoded_cards = []
    for row in cards:
        item = dict(row)
        for source_key, target_key, fallback in (
            ("visual_facts_json", "visual_facts", []),
            ("theses_json", "theses", []),
            ("confidence_json", "confidence", {}),
            ("entities_json", "entities", []),
            ("causal_links_json", "causal_links", []),
            ("goals_json", "goals", []),
            ("constraints_json", "constraints", []),
            ("uncertainties_json", "uncertainties", []),
        ):
            try:
                item[target_key] = json.loads(item.pop(source_key) or json.dumps(fallback))
            except Exception:
                item[target_key] = fallback
        image_path = item.get("image_path") or ""
        item["image_url"] = _protected_card_url(image_path) if image_path else ""
        item["image_role"] = "experience_memory_content"
        item["experience_unit"] = True
        decoded_cards.append(item)

    video_item = dict(video)
    try:
        video_item["tags"] = json.loads(video_item.pop("tags_json", "[]") or "[]")
    except Exception:
        video_item["tags"] = []
    try:
        video_item["corrects_card_ids"] = json.loads(video_item.pop("correction_of_json", "[]") or "[]")
    except Exception:
        video_item["corrects_card_ids"] = []
    try:
        video_item["correction_script"] = json.loads(video_item.pop("correction_script_json", "{}") or "{}")
    except Exception:
        video_item["correction_script"] = {}

    return {
        "video": video_item,
        "cards": decoded_cards,
        "memory_model": "multimodal Experience Unit: image + structured experience + perception",
    }


@app.post("/experience/{video_id}/enrich")
def enrich_existing_experience(video_id: str) -> dict[str, Any]:
    """
    Re-analyze an already stored source video and enrich existing Experience Units
    with the new structured fields WITHOUT regenerating or deleting their images.
    """
    with db() as conn:
        video = conn.execute(
            "SELECT * FROM videos WHERE video_id = ?", (video_id,)
        ).fetchone()

    if not video:
        raise HTTPException(status_code=404, detail="video not found")

    matches = sorted(_current_video_dir().glob(f"{video_id}.*"))
    if not matches:
        raise HTTPException(status_code=404, detail="source video file not found")

    video_path = matches[0]
    uploaded = None
    try:
        duration = float(video["duration_sec"])
        seg_method = str(video["segmentation_method"] or DEFAULT_SEGMENTATION) if "segmentation_method" in video.keys() else DEFAULT_SEGMENTATION
        candidates = detect_scene_change_candidates(video_path, duration) if seg_method == "adaptive" else []
        segments, detected_datetime, _segmentation_meta = analyze_video_with_key_rotation(
            video_path, duration, upload_timestamp=float(video["created_at"] or time.time()),
            segmentation_method=seg_method, candidate_boundaries=candidates, include_audio=True,
        )
        if detected_datetime.get("has_explicit_datetime"):
            with db() as conn:
                conn.execute(
                    """UPDATE videos SET memory_datetime=?, memory_datetime_iso=?, memory_datetime_source=?, memory_datetime_evidence=?, memory_datetime_confidence=? WHERE video_id=?""",
                    (
                        float(detected_datetime["timestamp"]),
                        str(detected_datetime.get("iso", "")),
                        str(detected_datetime.get("source", "spoken")),
                        str(detected_datetime.get("evidence", ""))[:1000],
                        str(detected_datetime.get("confidence", "LOW")),
                        video_id,
                    ),
                )

        updated = 0
        with db() as conn:
            for segment in segments:
                i = int(segment["segment_index"])
                card_id = f"{video_id}-CARD-{i + 1:02d}"
                exists = conn.execute(
                    "SELECT 1 FROM memory_cards WHERE card_id = ?", (card_id,)
                ).fetchone()
                if not exists:
                    continue

                vector = embed_text(retrieval_text(segment))
                conn.execute(
                    """
                    UPDATE memory_cards SET
                        summary = :summary,
                        context = :context,
                        situation = :situation,
                        before_state = :before_state,
                        decision = :decision,
                        decision_source = :decision_source,
                        action = :action,
                        outcome = :outcome,
                        after_state = :after_state,
                        goals_json = :goals_json,
                        constraints_json = :constraints_json,
                        uncertainties_json = :uncertainties_json,
                        visual_facts_json = :visual_facts_json,
                        audio_context = :audio_context,
                        theses_json = :theses_json,
                        confidence_json = :confidence_json,
                        entities_json = :entities_json,
                        causal_links_json = :causal_links_json,
                        embedding_json = :embedding_json
                    WHERE card_id = :card_id
                    """,
                    {
                        "card_id": card_id,
                        "summary": segment["summary"],
                        "context": segment["context"],
                        "situation": segment["situation"],
                        "before_state": segment["before_state"],
                        "decision": segment["decision"],
                        "decision_source": segment["decision_source"],
                        "action": segment["action"],
                        "outcome": segment["outcome"],
                        "after_state": segment["after_state"],
                        "goals_json": json.dumps(segment["goals"], ensure_ascii=False),
                        "constraints_json": json.dumps(segment["constraints"], ensure_ascii=False),
                        "uncertainties_json": json.dumps(segment["uncertainties"], ensure_ascii=False),
                        "visual_facts_json": json.dumps(segment["visual_facts"], ensure_ascii=False),
                        "audio_context": segment["audio_context"],
                        "theses_json": json.dumps(segment["theses"], ensure_ascii=False),
                        "confidence_json": json.dumps(segment["confidence"], ensure_ascii=False),
                        "entities_json": json.dumps(segment["entities"], ensure_ascii=False),
                        "causal_links_json": json.dumps(segment["causal_links"], ensure_ascii=False),
                        "embedding_json": json.dumps(vector),
                    },
                )
                updated += 1

        return {
            "ok": True,
            "video_id": video_id,
            "units_enriched": updated,
            "images_preserved": True,
            "message": "Experience fields and embeddings updated; existing memory images were preserved.",
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    finally:
        if uploaded is not None:
            try:
                client.files.delete(name=uploaded.name)
            except Exception:
                pass



def _relink_video_cards(conn: sqlite3.Connection, video_id: str) -> list[str]:
    """Normalize episode order and previous/next pointers after manual edits."""
    rows = conn.execute(
        "SELECT card_id FROM memory_cards WHERE video_id = ? ORDER BY segment_index, created_at, card_id",
        (video_id,),
    ).fetchall()
    ids = [str(row["card_id"]) for row in rows]
    for index, card_id in enumerate(ids):
        conn.execute(
            """
            UPDATE memory_cards
            SET segment_index = ?, previous_card_id = ?, next_card_id = ?
            WHERE card_id = ? AND video_id = ?
            """,
            (
                index,
                ids[index - 1] if index > 0 else "",
                ids[index + 1] if index + 1 < len(ids) else "",
                card_id,
                video_id,
            ),
        )
    return ids


def _episode_embedding_payload(description: str, summary: str = "") -> dict[str, Any]:
    return {
        "user_description": description.strip(),
        "summary": summary.strip() or description.strip(),
        "context": "",
        "situation": "",
        "before_state": "",
        "decision": "",
        "decision_source": "none",
        "action": "",
        "outcome": "",
        "after_state": "",
        "goals": [],
        "constraints": [],
        "uncertainties": [],
        "entities": [],
        "causal_links": [],
        "visual_facts": [],
        "audio_context": "",
        "theses": ["manual episode"],
    }


@app.patch("/memory/{video_id}/episodes/{card_id}")
def update_episode_description(video_id: str, card_id: str, req: EpisodeDescriptionUpdate) -> dict[str, Any]:
    description = str(req.description or "").strip()[:4000]
    with db() as conn:
        row = conn.execute(
            """
            SELECT card_id, summary, context, situation, before_state, decision, decision_source,
                   action, outcome, after_state, goals_json, constraints_json, uncertainties_json,
                   entities_json, causal_links_json, visual_facts_json, audio_context, theses_json
            FROM memory_cards WHERE video_id = ? AND card_id = ?
            """,
            (video_id, card_id),
        ).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="episode not found")
        segment = {
            "user_description": description,
            "summary": row["summary"] or "",
            "context": row["context"] or "",
            "situation": row["situation"] or "",
            "before_state": row["before_state"] or "",
            "decision": row["decision"] or "",
            "decision_source": row["decision_source"] or "none",
            "action": row["action"] or "",
            "outcome": row["outcome"] or "",
            "after_state": row["after_state"] or "",
            "goals": json.loads(row["goals_json"] or "[]"),
            "constraints": json.loads(row["constraints_json"] or "[]"),
            "uncertainties": json.loads(row["uncertainties_json"] or "[]"),
            "entities": json.loads(row["entities_json"] or "[]"),
            "causal_links": json.loads(row["causal_links_json"] or "[]"),
            "visual_facts": json.loads(row["visual_facts_json"] or "[]"),
            "audio_context": row["audio_context"] or "",
            "theses": json.loads(row["theses_json"] or "[]"),
        }
        try:
            vector = embed_text(retrieval_text(segment))
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"could not update episode embedding: {exc}") from exc
        conn.execute(
            "UPDATE memory_cards SET user_description = ?, embedding_json = ? WHERE video_id = ? AND card_id = ?",
            (description, json.dumps(vector), video_id, card_id),
        )
    return {"ok": True, "video_id": video_id, "card_id": card_id, "description": description}


@app.post("/memory/{video_id}/episodes")
async def add_episode(
    video_id: str,
    image: UploadFile = File(...),
    description: str = Form(""),
    after_card_id: str = Form(""),
) -> dict[str, Any]:
    description = str(description or "").strip()[:4000]
    raw = await image.read()
    if not raw:
        raise HTTPException(status_code=400, detail="episode image is empty")
    array = np.frombuffer(raw, dtype=np.uint8)
    decoded = cv2.imdecode(array, cv2.IMREAD_COLOR)
    if decoded is None:
        raise HTTPException(status_code=400, detail="unsupported image format")

    with db() as conn:
        video = conn.execute("SELECT 1 FROM videos WHERE video_id = ?", (video_id,)).fetchone()
        if not video:
            raise HTTPException(status_code=404, detail="video not found")
        rows = conn.execute(
            "SELECT card_id, segment_index FROM memory_cards WHERE video_id = ? ORDER BY segment_index, created_at, card_id",
            (video_id,),
        ).fetchall()
        insert_index = len(rows)
        if after_card_id:
            for row in rows:
                if str(row["card_id"]) == after_card_id:
                    insert_index = int(row["segment_index"]) + 1
                    break
        conn.execute(
            "UPDATE memory_cards SET segment_index = segment_index + 1 WHERE video_id = ? AND segment_index >= ?",
            (video_id, insert_index),
        )

        card_id = f"{video_id}-EP-{uuid.uuid4().hex[:12]}"
        image_path = _current_card_dir() / f"{card_id}.jpg"
        if not cv2.imwrite(str(image_path), decoded, [int(cv2.IMWRITE_JPEG_QUALITY), 92]):
            raise HTTPException(status_code=500, detail="could not save episode image")
        summary = description or "Пользователь добавил новый эпизод памяти."
        try:
            vector = embed_text(retrieval_text(_episode_embedding_payload(description, summary)))
        except Exception as exc:
            try:
                image_path.unlink(missing_ok=True)
            except Exception:
                pass
            raise HTTPException(status_code=502, detail=f"could not create episode embedding: {exc}") from exc

        now = time.time()
        conn.execute(
            """
            INSERT INTO memory_cards(
                card_id, video_id, segment_index, start_percent, end_percent,
                start_sec, end_sec, summary, user_description, episode_source,
                visual_facts_json, audio_context, theses_json, confidence_json,
                generation_prompt, image_path, embedding_json, created_at,
                context, situation, before_state, decision, decision_source, action,
                outcome, after_state, goals_json, constraints_json, uncertainties_json,
                entities_json, causal_links_json, previous_card_id, next_card_id
            ) VALUES (
                ?, ?, ?, -1, -1, -1, -1, ?, ?, 'manual',
                '[]', '', '["manual episode"]', '{}',
                '', ?, ?, ?,
                '', '', '', '', 'none', '', '', '', '[]', '[]', '[]', '[]', '[]', '', ''
            )
            """,
            (
                card_id, video_id, insert_index, summary, description,
                str(image_path), json.dumps(vector), now,
            ),
        )
        _relink_video_cards(conn, video_id)

    return {
        "ok": True,
        "video_id": video_id,
        "card_id": card_id,
        "description": description,
        "episode_source": "manual",
        "created_at": now,
        "image_url": _protected_card_url(str(image_path)),
    }


@app.delete("/memory/{video_id}/episodes/{card_id}")
def delete_episode(video_id: str, card_id: str) -> dict[str, Any]:
    with db() as conn:
        rows = conn.execute(
            "SELECT card_id, image_path FROM memory_cards WHERE video_id = ? ORDER BY segment_index",
            (video_id,),
        ).fetchall()
        target = next((row for row in rows if str(row["card_id"]) == card_id), None)
        if not target:
            raise HTTPException(status_code=404, detail="episode not found")
        if len(rows) <= 1:
            raise HTTPException(status_code=409, detail="cannot delete the last episode of a memory")
        image_path = Path(target["image_path"] or "")
        conn.execute("DELETE FROM memory_cards WHERE video_id = ? AND card_id = ?", (video_id, card_id))
        ids = _relink_video_cards(conn, video_id)

    if image_path and image_path.exists():
        try:
            image_path.unlink()
        except OSError:
            pass
    return {"ok": True, "video_id": video_id, "deleted_card_id": card_id, "remaining_episodes": len(ids)}


@app.patch("/memory/{video_id}/tags")
def update_memory_tags(video_id: str, req: TagsUpdateRequest) -> dict[str, Any]:
    tags = normalize_tags(req.tags)
    with db() as conn:
        exists = conn.execute(
            "SELECT 1 FROM videos WHERE video_id = ?",
            (video_id,),
        ).fetchone()
        if not exists:
            raise HTTPException(status_code=404, detail="video not found")
        conn.execute(
            "UPDATE videos SET tags_json = ? WHERE video_id = ?",
            (json.dumps(tags, ensure_ascii=False), video_id),
        )
    return {"video_id": video_id, "tags": tags}


@app.delete("/memory/{video_id}")
def delete_memory(video_id: str) -> dict[str, Any]:
    with db() as conn:
        video = conn.execute(
            "SELECT * FROM videos WHERE video_id = ?",
            (video_id,),
        ).fetchone()
        if not video:
            raise HTTPException(status_code=404, detail="video not found")
        card_rows = conn.execute(
            "SELECT image_path FROM memory_cards WHERE video_id = ?",
            (video_id,),
        ).fetchall()
        conn.execute("DELETE FROM memory_cards WHERE video_id = ?", (video_id,))
        conn.execute("DELETE FROM videos WHERE video_id = ?", (video_id,))

    removed_images = 0
    for row in card_rows:
        image_path = Path(row["image_path"] or "")
        if image_path and image_path.exists():
            try:
                image_path.unlink()
                removed_images += 1
            except OSError:
                pass

    for candidate in _current_video_dir().glob(f"{video_id}.*"):
        try:
            candidate.unlink()
        except OSError:
            pass

    return {
        "ok": True,
        "video_id": video_id,
        "removed_images": removed_images,
    }


@app.get("/experience/{video_id}")
def get_video_experience(video_id: str) -> dict[str, Any]:
    """Return ordered multimodal Experience Units for one video."""
    with db() as conn:
        video = conn.execute(
            "SELECT * FROM videos WHERE video_id = ?", (video_id,)
        ).fetchone()
        rows = conn.execute(
            """
            SELECT
                card_id, segment_index, start_percent, end_percent, start_sec, end_sec,
                summary, user_description, episode_source, context, situation, before_state, decision, decision_source,
                action, outcome, after_state, goals_json, constraints_json, uncertainties_json,
                visual_facts_json, audio_context, entities_json, causal_links_json,
                previous_card_id, next_card_id, confidence_json, image_path
            FROM memory_cards
            WHERE video_id = ?
            ORDER BY segment_index
            """,
            (video_id,),
        ).fetchall()

    if not video:
        raise HTTPException(status_code=404, detail="video not found")

    chain = []
    for row in rows:
        image_path = row["image_path"] or ""
        chain.append(
            {
                "card_id": row["card_id"],
                "experience_unit": True,
                "segment_index": row["segment_index"],
                "segment": f"{row['start_percent']}-{row['end_percent']}%",
                "start_sec": row["start_sec"],
                "end_sec": row["end_sec"],
                "summary": row["summary"],
                "user_description": row["user_description"] or "",
                "episode_source": row["episode_source"] or "generated",
                "context": row["context"],
                "situation": row["situation"],
                "before_state": row["before_state"],
                "decision": row["decision"],
                "decision_source": row["decision_source"],
                "action": row["action"],
                "outcome": row["outcome"],
                "after_state": row["after_state"],
                "goals": json.loads(row["goals_json"] or "[]"),
                "constraints": json.loads(row["constraints_json"] or "[]"),
                "uncertainties": json.loads(row["uncertainties_json"] or "[]"),
                "visual_facts": json.loads(row["visual_facts_json"] or "[]"),
                "audio_context": row["audio_context"],
                "entities": json.loads(row["entities_json"] or "[]"),
                "causal_links": json.loads(row["causal_links_json"] or "[]"),
                "previous_card_id": row["previous_card_id"],
                "next_card_id": row["next_card_id"],
                "confidence": json.loads(row["confidence_json"] or "{}"),
                "image_path": image_path,
                "image_url": _protected_card_url(image_path) if image_path else "",
                "image_role": "experience_memory_content",
            }
        )

    return {
        "video": dict(video),
        "experience_model": "context -> situation -> before_state -> decision -> action -> outcome -> after_state",
        "multimodal_unit": "image + structured experience + visual/audio perception",
        "image_policy": "image is memory content; verified source fields prevail if generated pixels conflict",
        "causality_policy": "only explicitly supported causal links are stored",
        "segments": chain,
    }

