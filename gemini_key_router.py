from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from google import genai

PACIFIC_TZ = ZoneInfo("America/Los_Angeles")


def split_env_list(name: str) -> list[str]:
    raw = os.getenv(name, "")
    return [x.strip() for x in re.split(r"[,;\n]+", raw) if x.strip()]


def mask_key(key: str) -> str:
    return f"{key[:4]}…{key[-4:]}" if len(key) > 10 else "***"


def next_pacific_midnight_ts() -> float:
    now = datetime.now(PACIFIC_TZ)
    tomorrow = (now + timedelta(days=1)).date()
    return datetime.combine(tomorrow, datetime.min.time(), tzinfo=PACIFIC_TZ).timestamp()


@dataclass
class KeyEntry:
    key: str
    project: str
    client: Any


class GeminiKeyRouter:
    """Project-aware Gemini key rotation.

    Google applies Gemini API quotas per Cloud project, not per API key. Keys that
    belong to the same project therefore share RPD/RPM/TPM. When a daily quota is
    detected, this router cools down the whole project until midnight Pacific.
    """

    def __init__(self, state_path: Path):
        keys = split_env_list("GEMINI_API_KEYS")
        legacy = os.getenv("GEMINI_API_KEY", "").strip()
        if legacy and legacy not in keys:
            keys.append(legacy)
        if not keys:
            raise RuntimeError("Set GEMINI_API_KEYS (comma-separated) or GEMINI_API_KEY in .env")

        projects = split_env_list("GEMINI_API_KEY_PROJECTS")
        while len(projects) < len(keys):
            projects.append(f"project-{len(projects)+1}")
        projects = projects[: len(keys)]

        self.entries = [KeyEntry(k, projects[i], genai.Client(api_key=k)) for i, k in enumerate(keys)]
        self.state_path = state_path
        self.index = 0
        self.project_cooldown_until: dict[str, float] = {}
        self.disabled_keys: set[int] = set()
        self._load()
        self.ensure_current_available()

    @property
    def client(self):
        return self.entries[self.index].client

    @property
    def current_project(self) -> str:
        return self.entries[self.index].project

    def _load(self):
        try:
            d = json.loads(self.state_path.read_text(encoding="utf-8"))
            self.index = int(d.get("index", 0)) % len(self.entries)
            now = time.time()
            self.project_cooldown_until = {
                str(k): float(v) for k, v in (d.get("project_cooldown_until") or {}).items()
                if float(v) > now
            }
            self.disabled_keys = {int(x) for x in (d.get("disabled_keys") or [])}
        except Exception:
            pass

    def _save(self):
        try:
            self.state_path.parent.mkdir(parents=True, exist_ok=True)
            self.state_path.write_text(json.dumps({
                "index": self.index,
                "project_cooldown_until": self.project_cooldown_until,
                "disabled_keys": sorted(self.disabled_keys),
            }, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception:
            pass

    def is_available(self, idx: int) -> bool:
        if idx in self.disabled_keys:
            return False
        project = self.entries[idx].project
        until = float(self.project_cooldown_until.get(project, 0.0))
        if until and until <= time.time():
            self.project_cooldown_until.pop(project, None)
            self._save()
            return True
        return not until

    def ensure_current_available(self):
        if self.is_available(self.index):
            return
        self.rotate(prefer_new_project=True, reason="startup/current unavailable")

    def rotate(self, *, prefer_new_project: bool = True, reason: str = ""):
        old = self.index
        old_project = self.entries[old].project
        n = len(self.entries)
        order = [(old + step) % n for step in range(1, n + 1)]
        if prefer_new_project:
            order.sort(key=lambda i: (self.entries[i].project == old_project, (i - old) % n))
        for idx in order:
            if self.is_available(idx):
                self.index = idx
                self._save()
                print(
                    f"[Gemini rotation] {mask_key(self.entries[old].key)} ({old_project}) -> "
                    f"{mask_key(self.entries[idx].key)} ({self.entries[idx].project}); {reason}"
                )
                return self.client
        raise RuntimeError("All Gemini keys/projects are unavailable or cooling down.")

    def mark_daily_exhausted(self, idx: int | None = None, *, reason: str = ""):
        idx = self.index if idx is None else idx
        project = self.entries[idx].project
        self.project_cooldown_until[project] = next_pacific_midnight_ts()
        self._save()
        print(f"[Gemini quota] project={project} cooled down until midnight Pacific; {reason}")

    def disable_current_key(self, *, reason: str = ""):
        self.disabled_keys.add(self.index)
        self._save()
        print(f"[Gemini key disabled] {mask_key(self.entries[self.index].key)}; {reason}")

    def status(self) -> dict[str, Any]:
        now = time.time()
        return {
            "keys_configured": len(self.entries),
            "projects_configured": len({e.project for e in self.entries}),
            "all_keys_use_distinct_projects": len({e.project for e in self.entries}) == len(self.entries),
            "quota_scope": "per Google Cloud project, not per API key",
            "daily_reset": "midnight Pacific Time",
            "current_index": self.index + 1,
            "current_project": self.current_project,
            "keys": [
                {
                    "index": i + 1,
                    "key": mask_key(e.key),
                    "project": e.project,
                    "active": i == self.index,
                    "disabled": i in self.disabled_keys,
                    "available": self.is_available(i),
                    "cooldown_until": (
                        datetime.fromtimestamp(self.project_cooldown_until.get(e.project, 0), PACIFIC_TZ).isoformat()
                        if self.project_cooldown_until.get(e.project, 0) > now else ""
                    ),
                }
                for i, e in enumerate(self.entries)
            ],
        }


def looks_like_daily_quota(exc: Exception) -> bool:
    text = str(exc).lower().replace("_", " ")
    return "429" in text and any(x in text for x in (
        "requests per day", "request per day", "per day", "daily", "rpd", "perday"
    ))
