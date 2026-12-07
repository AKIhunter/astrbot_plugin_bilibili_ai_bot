"""BiliBot → LivingEmotion 极简事件桥。

只上报插件内部完成、AstrBot 事件总线看不到的动作（例如看完视频后的评价）。
LE 不在、能力不匹配或发送失败时只写 debug 日志，不影响评价、LivingMemory
写入或看片主流程。
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import math
import time
from typing import Any

from astrbot.api import logger

LIVINGEMOTION_PLUGIN = "astrbot_plugin_livingemotion"
API_TIMEOUT = 1.0
_TASKS: set[asyncio.Task] = set()


class _SourceUnavailable(ValueError):
    """Internal reason code only; never retain provider exception text."""


def _config(plugin: Any, key: str, default: Any = None) -> Any:
    settings = getattr(plugin, "settings", None)
    getter = getattr(settings, "get", None)
    if callable(getter):
        try:
            value = getter(key)
            if value is not None:
                return value
        except Exception:
            pass
    config = getattr(plugin, "config", None)
    if isinstance(config, dict):
        return config.get(key, default)
    return default


def _identifier(value: Any) -> str:
    if isinstance(value, bool) or not isinstance(value, (str, int)):
        return ""
    text = str(value).strip()
    return text if text not in {"", "0", "None", "null"} and len(text) <= 512 else ""


def _fingerprint(value: Any) -> str:
    return hashlib.sha256(json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
        allow_nan=False,
    ).encode()).hexdigest()


def _livingemotion(plugin: Any) -> Any:
    try:
        metadata = plugin.context.get_registered_star(LIVINGEMOTION_PLUGIN)
    except Exception:
        return None
    if metadata is None or getattr(metadata, "activated", True) is False:
        return None
    return getattr(getattr(metadata, "star_cls", None), "api", None)


def _current_api(plugin: Any, api: Any) -> bool:
    try:
        metadata = plugin.context.get_registered_star(LIVINGEMOTION_PLUGIN)
    except Exception:
        return False
    return bool(getattr(metadata, "activated", False)
                and getattr(getattr(metadata, "star_cls", None), "api", None) is api)


async def _provider(plugin: Any) -> tuple[Any, dict]:
    api = _livingemotion(plugin)
    if getattr(api, "api_version", None) != 1:
        return None, {}
    caps = await asyncio.wait_for(api.get_capabilities(), API_TIMEOUT)
    if (not isinstance(caps, dict) or caps.get("api_version") != 1
            or caps.get("status") != "ok" or caps.get("enabled") is False
            or "ingest_event" not in caps.get("operations", [])
            or not callable(getattr(api, "ingest_event", None))):
        return None, {}
    return api, caps


async def _persona(plugin: Any) -> tuple[str, str]:
    context = getattr(plugin, "context", None)
    manager = getattr(context, "persona_manager", None)
    persona: Any = None
    if manager is not None:
        for kwargs in ({}, {"umo": ""}):
            try:
                persona = await manager.get_default_persona_v3(**kwargs)
                break
            except TypeError:
                continue
            except Exception:
                break
    name, prompt = "", ""
    if isinstance(persona, dict):
        name = str(persona.get("name") or "").strip()
        prompt = str(persona.get("prompt") or "")
    elif persona is not None:
        name = str(getattr(persona, "name", "") or "").strip()
        prompt = str(getattr(persona, "prompt", "") or "")
    persona_id = name or "bilibot"
    revision = _fingerprint([
        persona_id, prompt, str(_config(plugin, "CUSTOM_SYSTEM_PROMPT", "")),
    ])
    return persona_id, revision


async def _context(plugin: Any, api: Any, caps: dict) -> dict:
    account = _identifier(_config(plugin, "DEDE_USER_ID", ""))
    if not account:
        raise _SourceUnavailable("missing_bot_account")
    if ("resolve_producer_context" not in caps.get("operations", [])
            or "private" not in caps.get("scene_kinds", [])):
        raise _SourceUnavailable("producer_context_unsupported")
    persona_id, persona_revision = await _persona(plugin)
    source = {
        "producer": "bilibot", "bot_account": account,
        "adapter_id": "bilibot:" + account, "platform": "bili",
        "scene_kind": "private", "scene_id": account, "account_id": account,
        "persona_id": persona_id, "persona_revision": persona_revision,
    }
    if not _current_api(plugin, api):
        raise _SourceUnavailable("provider_reloaded")
    resolved = await asyncio.wait_for(api.resolve_producer_context(source), API_TIMEOUT)
    if not _current_api(plugin, api):
        raise _SourceUnavailable("provider_reloaded")
    if (not isinstance(resolved, dict) or resolved.get("api_version") != 1
            or resolved.get("status") != "ok" or not isinstance(resolved.get("data"), dict)):
        raise _SourceUnavailable("producer_context_unavailable")
    scope = resolved["data"]
    if (scope.get("instance_id") != caps.get("instance_id")
            or any(scope.get(key) != source[key] for key in (
                "adapter_id", "platform", "scene_kind", "scene_id", "account_id",
                "persona_id", "persona_revision"))
            or scope.get("route") is not None or not scope.get("audience")):
        raise _SourceUnavailable("producer_context_mismatch")
    return scope


def _score_signal(score: float) -> tuple[str, float]:
    """评分换算成 LE 信号：7.5 以上开心，3.5 以下失望，中间按普通互动。"""
    if score >= 7.5:
        signal = "joy"
    elif score <= 3.5:
        signal = "disappointment"
    else:
        signal = "interaction"
    strength = round(max(0.2, min(1.0, abs(score - 5.5) / 4.5)), 3)
    return signal, strength


async def _report(plugin: Any, evaluation: dict, video_info: dict) -> dict | None:
    try:
        api, caps = await _provider(plugin)
        if api is None:
            return None
        scope = await _context(plugin, api, caps)
        bvid = _identifier(video_info.get("bvid"))
        try:
            score = float(evaluation.get("score"))
        except (TypeError, ValueError):
            return None
        if not bvid or not math.isfinite(score):
            return None
        signal, strength = _score_signal(score)
        occurred_at = time.time()
        source_id = f"video:{bvid}:{int(occurred_at)}"
        title = " ".join(str(video_info.get("title") or "").split())[:40]
        summary = (f"看完B站视频《{title}》，评分 {score:.1f}/10" if title
                   else f"看完一个B站视频，评分 {score:.1f}/10")
        event = {
            "producer": "bilibot", "event_type": "video_evaluated",
            "event_id": _fingerprint([
                "bilibot", scope.get("instance_id", ""), source_id,
            ]),
            "source_id": source_id, "context": scope,
            "actor_role": "bot", "actor_id": str(scope.get("bot_id") or ""),
            "occurred_at": occurred_at, "reliable_source": True,
            "body": summary, "signals": [signal], "confidence": strength,
        }
        result = await asyncio.wait_for(api.ingest_event(event), API_TIMEOUT)
        if not isinstance(result, dict) or result.get("status") not in ("accepted", "duplicate"):
            logger.debug(f"[BiliBot] LE 事件未接收: {result!r}")
        return result
    except _SourceUnavailable as exc:
        logger.debug(f"[BiliBot] LE 事件跳过: {exc}")
    except asyncio.TimeoutError:
        logger.debug("[BiliBot] LE 事件上报超时")
    except Exception as exc:
        logger.debug(f"[BiliBot] LE 事件上报失败: {exc!r}")
    return None


def _finished(task: asyncio.Task) -> None:
    _TASKS.discard(task)
    try:
        if task.cancelled():
            return
        exc = task.exception()
    except Exception:
        return
    if exc:
        logger.debug(f"[BiliBot] LE 事件任务失败: {exc!r}")


def report_video_evaluated(plugin: Any, evaluation: Any, video_info: Any) -> None:
    """同步入口：只投递后台任务，调用方不等待，失败不改评价或主流程。"""
    try:
        if _livingemotion(plugin) is None:
            return
        snapshot_eval = {
            "score": (evaluation or {}).get("score"),
            "mood": str((evaluation or {}).get("mood") or "")[:10],
        }
        snapshot_video = {
            "bvid": str((video_info or {}).get("bvid") or "")[:64],
            "title": str((video_info or {}).get("title") or "")[:80],
        }
        task = asyncio.get_running_loop().create_task(
            _report(plugin, snapshot_eval, snapshot_video))
    except RuntimeError:
        logger.debug("[BiliBot] 无事件循环，跳过 LE 事件上报")
        return
    except Exception as exc:
        logger.debug(f"[BiliBot] LE 事件投递失败: {exc!r}")
        return
    _TASKS.add(task)
    task.add_done_callback(_finished)
