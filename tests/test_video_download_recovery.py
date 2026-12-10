"""下载链路回归：DASH 音视频合并、CDN 回退、同视频串行、失败清理。"""
import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from core.infra.video_files import VideoFiles

COOKIES = {"SESSDATA": "s", "BILI_JCT": "j", "DEDE_USER_ID": "1"}


def engine(tmp_path, run_process):
    host = SimpleNamespace(
        config=dict(COOKIES),
        settings=SimpleNamespace(get=lambda key, default=None: COOKIES.get(key, default)),
        processes=SimpleNamespace(_run_process=run_process),
    )
    return VideoFiles(host)


def metadata(host="cn-sh-cc-01-01.bilivideo.com"):
    return {
        "formats": [{
            "url": f"https://{host}/video?sign=fixture",
            "fragments": [{"url": f"https://{host}/fragment?sign=fixture"}],
        }],
    }


def test_format_selector_includes_dash_video_plus_audio():
    vf = engine(None, None)
    formats = vf._format_fallbacks(720)
    assert any(
        "bestvideo[ext=mp4][height<=360]+bestaudio[ext=m4a]" in item
        for item in formats
    )
    assert "bestvideo+bestaudio/best" in formats


@pytest.mark.asyncio
async def test_cdn_fallback_swaps_hosts_and_uses_info_json(tmp_path):
    calls = []

    async def run_process(*args, timeout=None):
        calls.append(list(args))
        if "-J" in args:
            return 0, json.dumps(metadata()), ""
        if "--load-info-json" in args:
            info_file = args[args.index("--load-info-json") + 1]
            info = json.loads(Path(info_file).read_text(encoding="utf-8"))
            assert "upos-sz-mirrorcos.bilivideo.com" in info["formats"][0]["url"]
            assert "upos-sz-mirrorcos.bilivideo.com" in info["formats"][0]["fragments"][0]["url"]
            (tmp_path / "BV1.mp4").write_bytes(b"x")
            return 0, "", ""
        return 1, "", "unexpected command"

    vf = engine(tmp_path, run_process)
    vf._reachable_cdn_host = AsyncMock(side_effect=["", vf._CDN_MIRROR_HOSTS[0]])
    result = await vf._download_via_reachable_cdn(
        "BV1", 480, str(tmp_path / "cookies.txt"),
        output_dir=str(tmp_path), duration=60,
    )

    assert result == str(tmp_path / "BV1.mp4")
    assert any("--load-info-json" in call for call in calls)
    assert not (tmp_path / "_cdn_BV1.json").exists()


@pytest.mark.asyncio
async def test_direct_download_has_socket_timeout_and_retries(tmp_path):
    calls = []

    async def run_process(*args, timeout=None):
        calls.append(list(args))
        (tmp_path / "BV1.mp4").write_bytes(b"x")
        return 0, "", ""

    vf = engine(tmp_path, run_process)
    vf._download_via_reachable_cdn = AsyncMock(return_value=None)
    result = await vf._download_video("BV1", output_dir=str(tmp_path), duration=60)

    assert result
    command = calls[0]
    assert "--socket-timeout" in command
    assert "--retries" in command


@pytest.mark.asyncio
async def test_concurrent_downloads_run_once(tmp_path):
    state = {"active": 0, "max_active": 0, "load_calls": 0}

    async def run_process(*args, timeout=None):
        if "-J" in args:
            return 0, json.dumps(metadata()), ""
        if "--load-info-json" in args:
            state["load_calls"] += 1
            state["active"] += 1
            state["max_active"] = max(state["max_active"], state["active"])
            await asyncio.sleep(0.05)
            (tmp_path / "BV1.mp4").write_bytes(b"x")
            state["active"] -= 1
            return 0, "", ""
        return 1, "", "unexpected command"

    vf = engine(tmp_path, run_process)
    vf._reachable_cdn_host = AsyncMock(side_effect=["", vf._CDN_MIRROR_HOSTS[0]])
    first, second = await asyncio.gather(
        vf._download_video("BV1", output_dir=str(tmp_path), duration=60),
        vf._download_video("BV1", output_dir=str(tmp_path), duration=60),
    )

    assert first == second == str(tmp_path / "BV1.mp4")
    assert state["load_calls"] == 1
    assert state["max_active"] == 1


@pytest.mark.asyncio
async def test_failed_download_cleans_partial_files(tmp_path):
    (tmp_path / "BV1.part").write_bytes(b"partial")

    async def run_process(*args, timeout=None):
        return 1, "", "ERROR: Requested format is not available"

    vf = engine(tmp_path, run_process)
    vf._download_via_reachable_cdn = AsyncMock(return_value=None)
    result = await vf._download_video("BV1", output_dir=str(tmp_path), duration=60)

    assert result is None
    assert not (tmp_path / "BV1.part").exists()
    assert not (tmp_path / "BV1_cookies.txt").exists()
