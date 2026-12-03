"""只回放分镜路由、OCR 调用和帧绑定；不会下载视频或请求上游模型。"""
import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from test_autonomous_ranges import _install_astrbot_stub

_install_astrbot_stub()

from core.domain.video_watch import VideoWatch
from core.infra.vision import Vision
from core.server_ext.media import storyboard, storyboard_text
from core.settings import Settings
from core.video_diagnostics import get_call_diagnostic
from core.video_timeline import VideoTimelineError, parse_storyboard_watch


def reply(**fields):
    return json.dumps({
        "timeline": [{"frame_id": 2, "visual": "坦克转动炮塔"}],
        "impression": "积木拼装过程", "audio": "有人讲话",
        "sensitive": False, "comment_hint": "聊拼装", **fields,
    }, ensure_ascii=False)


@pytest.fixture
def isolated_board(tmp_path, monkeypatch):
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"0" * 2048)
    paths = [tmp_path / f"{name}.jpg" for name in ("grid", "detail")]

    def render(*args, **kwargs):
        for path in paths:
            path.write_bytes(b"stub image")
        return {
            "grid_path": str(paths[0]),
            "text_detail": {"path": str(paths[1]), "manifest": "文字裁切[1] 对应宫格[1]"},
        }

    monkeypatch.setattr(storyboard, "_ffprobe_duration", lambda path: 30)
    monkeypatch.setattr(storyboard, "_sample_dense_frames",
                        lambda *a: [(3, "dense-1"), (8, "dense-2")])
    monkeypatch.setattr(storyboard, "_detect_cuts", lambda frames: [False, False])
    monkeypatch.setattr(storyboard, "_extract_hires_frames", lambda *a: ["hi-1", "hi-2"])
    monkeypatch.setattr(storyboard, "_render_storyboard", render)
    ocr = Mock(return_value={"frames": [
        {"frame_id": 1, "texts": ["本地片头"], "status": "ok"},
        {"frame_id": 2, "texts": [], "status": "no_text"},
    ]})
    monkeypatch.setattr(storyboard_text, "read_storyboard_text", ocr)
    return SimpleNamespace(video=video, paths=paths, ocr=ocr)


def make_watch(clip, config, raw=None):
    provider_call = AsyncMock(return_value=SimpleNamespace(completion_text=raw))
    api_call = AsyncMock(return_value=SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=raw))]))
    host = SimpleNamespace(
        config=config, settings=Settings(config),
        context=SimpleNamespace(llm_generate=provider_call), _video_vision_client=None,
        _image_vision_client=SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=api_call))),
        video_files=SimpleNamespace(
            _download_video=AsyncMock(return_value=str(clip)),
            _slice_video_segments=AsyncMock(return_value=[str(clip)]),
            _extract_video_frames=AsyncMock(return_value=[]),
            _cleanup_video_artifacts=Mock(),
        ),
    )
    host.vision = Vision(host)
    return VideoWatch(host), provider_call, api_call


@pytest.mark.parametrize("route,same_as_video", [("provider", True), ("provider", False), ("api", False)])
def test_image_model_reads_board_and_text_in_one_call(isolated_board, route, same_as_video):
    sample = isolated_board
    config = {"VIDEO_VISION_PROVIDER_ID": "images" if same_as_video else "video"}
    # Also fill the independent API in the provider case: configured provider must win.
    config.update(IMAGE_VISION_API_KEY="test-key", IMAGE_VISION_MODEL="image-model")
    if route == "provider":
        config["IMAGE_VISION_PROVIDER_ID"] = "images"
    raw = reply(frame_text=[{"frame_id": 1, "texts": ["片头标题"]}, {"frame_id": 2, "texts": []}],
                **({"comment": {"decision": "skip", "text": ""}} if same_as_video else {}))
    watch, provider, api = make_watch(sample.video, config, raw)
    result = asyncio.run(watch._analyze_single_segment(
        str(sample.video), {}, "none", config["VIDEO_VISION_PROVIDER_ID"], None, None,
        offset=60, length=30, comment={"system_prompt": "当前人设", "prompt": "评论专用提示词"}))

    sample.ocr.assert_not_called()
    assert result["timeline"] == [(63, "画面文字（视觉模型识别）：「片头标题」"), (68, "坦克转动炮塔")]
    assert result["audio"] == "听不到"
    assert (result.get("comment") == "") == same_as_video
    if route == "provider":
        provider.assert_awaited_once()
        api.assert_not_called()
        kwargs = provider.await_args.kwargs
        assert kwargs["chat_provider_id"] == "images"
        assert kwargs["max_tokens"] == 8000
        assert kwargs.get("system_prompt") == ("当前人设" if same_as_video else None)
        content = kwargs["prompt"]
    else:
        api.assert_awaited_once()
        provider.assert_not_called()
        assert api.await_args.kwargs["model"] == "image-model"
        assert api.await_args.kwargs["max_tokens"] == 8000
        messages = api.await_args.kwargs["messages"]
        assert [message["role"] for message in messages] == ["user"]
        content = messages[0]["content"]
    assert [part["type"] for part in content] == ["image_url", "image_url", "text"]
    assert '"frame_text"' in content[-1]["text"] and "本地OCR" not in content[-1]["text"]
    assert ("评论专用提示词" in content[-1]["text"]) == same_as_video
    assert all(not path.exists() for path in sample.paths)
    assert not Path(str(sample.video).replace(".mp4", "_storyboard")).exists()


@pytest.mark.parametrize("video_provider", ["", "video"])
def test_image_model_can_run_without_a_working_video_model(isolated_board, video_provider):
    watch, provider, api = make_watch(isolated_board.video, {
        "VIDEO_VISION_PROVIDER_ID": video_provider, "VIDEO_VISION_FORMAT": "openai",
        "IMAGE_VISION_PROVIDER_ID": "images",
    }, reply(frame_text=[]))
    if video_provider:
        async def fail_video_only(**kwargs):
            if kwargs["chat_provider_id"] == video_provider:
                raise ValueError("unauthorized")
            return SimpleNamespace(completion_text=reply(frame_text=[]))
        provider.side_effect = fail_video_only
    result = asyncio.run(watch._analyze_video_media({"bvid": "BV1234567890", "duration": 30}))
    assert "坦克转动炮塔" in result and "画面文字" not in result
    assert [(call.kwargs["chat_provider_id"], call.kwargs["prompt"][0]["type"]) for call in provider.await_args_list] == (
        [("video", "video_url")] * bool(video_provider) + [("images", "image_url")]
    )
    isolated_board.ocr.assert_not_called()
    api.assert_not_called()


@pytest.mark.parametrize("raw", [None, reply(frame_text=[{"frame_id": 8, "texts": ["不存在"]}])])
def test_image_model_failure_never_falls_back_to_ocr(isolated_board, raw):
    watch, provider, api = make_watch(isolated_board.video, {
        "VIDEO_VISION_PROVIDER_ID": "video", "IMAGE_VISION_PROVIDER_ID": "images",
        "IMAGE_VISION_API_KEY": "test-key", "IMAGE_VISION_MODEL": "image-model",
        "VIDEO_VISUAL_ANALYSIS_POLICY": "always",
    }, raw)
    watch._build_joint_context = AsyncMock(return_value={"subtitle": "原视频字幕"})
    watch._analyze_video_text = AsyncMock(return_value="字幕回退")
    video_info = {"bvid": "BV1234567890", "duration": 30}
    assert asyncio.run(watch._analyze_video_with_vision_inner(video_info)) == "字幕回退"
    assert video_info["analysis_basis"] == "subtitles"
    # 空正文会重试一次；格式字段错误（非 invalid_json）不重试。
    assert provider.await_count == (2 if raw is None else 1)
    assert provider.await_args.kwargs["chat_provider_id"] == "images"
    api.assert_not_called()
    isolated_board.ocr.assert_not_called()
    watch.video_files._extract_video_frames.assert_not_called()
    assert all(not path.exists() for path in isolated_board.paths)


def test_empty_body_retries_once_then_succeeds(isolated_board):
    watch, provider, api = make_watch(isolated_board.video, {
        "VIDEO_VISION_PROVIDER_ID": "video",
        "IMAGE_VISION_PROVIDER_ID": "images",
    })
    provider.side_effect = [
        SimpleNamespace(completion_text=""),
        SimpleNamespace(completion_text=reply(frame_text=[])),
    ]
    result = asyncio.run(watch._analyze_single_segment(
        str(isolated_board.video), {}, "none", "video", None, None, offset=0, length=30))
    assert provider.await_count == 2
    assert result["timeline"] == [(8, "坦克转动炮塔")]
    assert result["mode"] == "frames"
    isolated_board.ocr.assert_not_called()
    api.assert_not_called()


def test_invalid_json_retries_once_then_succeeds(isolated_board):
    watch, provider, api = make_watch(isolated_board.video, {
        "VIDEO_VISION_PROVIDER_ID": "video",
        "IMAGE_VISION_PROVIDER_ID": "images",
    })
    provider.side_effect = [
        SimpleNamespace(completion_text="这不是 JSON"),
        SimpleNamespace(completion_text=reply(frame_text=[])),
    ]
    result = asyncio.run(watch._analyze_single_segment(
        str(isolated_board.video), {}, "none", "video", None, None, offset=0, length=30))
    assert provider.await_count == 2
    assert result["timeline"] == [(8, "坦克转动炮塔")]
    isolated_board.ocr.assert_not_called()
    api.assert_not_called()


@pytest.mark.parametrize("bad_body", ["", "这不是 JSON"])
def test_retry_is_bounded_to_one_time(isolated_board, bad_body):
    calls = 0

    async def always_bad(**kwargs):
        nonlocal calls
        calls += 1
        return SimpleNamespace(completion_text=bad_body)

    watch, provider, api = make_watch(isolated_board.video, {
        "VIDEO_VISION_PROVIDER_ID": "video",
        "IMAGE_VISION_PROVIDER_ID": "images",
    })
    provider.side_effect = always_bad
    result = asyncio.run(watch._analyze_single_segment(
        str(isolated_board.video), {}, "none", "video", None, None, offset=0, length=30))
    assert result is None
    assert calls == 2
    isolated_board.ocr.assert_not_called()
    api.assert_not_called()


def test_non_invalid_schema_error_does_not_retry(isolated_board):
    watch, provider, api = make_watch(isolated_board.video, {
        "VIDEO_VISION_PROVIDER_ID": "video",
        "IMAGE_VISION_PROVIDER_ID": "images",
    })
    provider.return_value = SimpleNamespace(completion_text=reply(timeline=[]))
    result = asyncio.run(watch._analyze_single_segment(
        str(isolated_board.video), {}, "none", "video", None, None, offset=0, length=30))
    assert result is None
    assert provider.await_count == 1
    isolated_board.ocr.assert_not_called()


def test_vision_timeout_defaults_to_240_seconds():
    host = SimpleNamespace(config={}, settings=Settings({}))
    assert Vision(host)._vision_timeout_seconds() == 240


def test_vision_timeout_reads_configured_value():
    config = {"VISION_REQUEST_TIMEOUT_SECONDS": 300}
    host = SimpleNamespace(config=config, settings=Settings(config))
    assert Vision(host)._vision_timeout_seconds() == 300


@pytest.mark.parametrize("config", [{}, {"IMAGE_VISION_API_KEY": "incomplete"}])
def test_missing_dedicated_model_keeps_local_ocr(isolated_board, config):
    watch, provider, api = make_watch(isolated_board.video, {"VIDEO_VISION_PROVIDER_ID": "video", **config}, reply())
    result = asyncio.run(watch._analyze_video_media({"bvid": "BV1234567890", "duration": 30}))
    assert "[00:03] 画面文字（本地OCR）：「本地片头」" in result
    isolated_board.ocr.assert_called_once_with(["hi-1", "hi-2"])
    provider.assert_awaited_once()
    assert provider.await_args.kwargs["chat_provider_id"] == "video"
    api.assert_not_called()


def test_video_direct_success_still_uses_video_model_only(isolated_board):
    watch, provider, api = make_watch(isolated_board.video, {
        "VIDEO_VISION_PROVIDER_ID": "video", "VIDEO_VISION_FORMAT": "openai",
        "IMAGE_VISION_PROVIDER_ID": "images",
    }, reply(timeline=[{"at": 2, "text": "视频直读画面"}]))
    result = asyncio.run(watch._analyze_video_media({"bvid": "BV1234567890", "duration": 30}))
    assert "[00:02] 视频直读画面" in result
    provider.assert_awaited_once()
    assert provider.await_args.kwargs["chat_provider_id"] == "video"
    assert provider.await_args.kwargs["prompt"][0]["type"] == "video_url"
    api.assert_not_called()
    isolated_board.ocr.assert_not_called()


def test_disabling_storyboard_does_not_activate_image_model(isolated_board):
    watch, provider, api = make_watch(isolated_board.video, {
        "VIDEO_STORYBOARD_ENABLED": False, "IMAGE_VISION_PROVIDER_ID": "images",
    })
    assert asyncio.run(watch._analyze_video_media({"bvid": "BV1234567890", "duration": 30})) is None
    watch.video_files._download_video.assert_not_called()
    provider.assert_not_called()
    api.assert_not_called()
    isolated_board.ocr.assert_not_called()


@pytest.mark.parametrize("frame_text", [
    [{"frame_id": 1, "at": 99, "texts": ["假时间"]}],
    [{"frame_id": True, "texts": ["无效编号"]}],
    [{"frame_id": 1, "texts": ["重复"]}] * 2,
    [{"frame_id": 1, "texts": ["超过上限"] * 3}],
    [{"frame_id": 1, "texts": ["说明\n另起一行"]}],
    [{"frame_id": 1, "texts": ["长" * 81]}],
])
def test_bad_model_text_is_not_written_to_timeline(frame_text):
    with pytest.raises(VideoTimelineError):
        parse_storyboard_watch(reply(frame_text=frame_text), {"selected_timestamps": [3, 8]}, model_text=True)


def test_frame_text_two_lines_of_80_is_accepted():
    result = parse_storyboard_watch(
        reply(frame_text=[{"frame_id": 1, "texts": ["字" * 80, "文" * 80]}]),
        {"selected_timestamps": [3, 8]},
        model_text=True,
    )
    assert [text for _, text in result["timeline"] if "视觉模型识别" in text] == [
        "画面文字（视觉模型识别）：「" + "字" * 80 + "」",
        "画面文字（视觉模型识别）：「" + "文" * 80 + "」",
    ]


@pytest.mark.parametrize("config, expected", [
    ({}, 8000),
    ({"VISION_SEGMENT_MAX_TOKENS": 12000}, 12000),
    ({"VISION_SEGMENT_MAX_TOKENS": 500}, 1000),
    ({"VISION_SEGMENT_MAX_TOKENS": 20000}, 16000),
])
def test_segment_max_tokens_reads_config_and_clamps(config, expected, tmp_path):
    watch, _, _ = make_watch(tmp_path / "clip.mp4", config)
    assert watch._segment_max_tokens() == expected


def test_segment_max_tokens_falls_back_to_8000_without_schema_default():
    watch = VideoWatch(SimpleNamespace(config={}, settings=Settings({}, defaults={})))
    assert watch._segment_max_tokens() == 8000


def test_configured_segment_max_tokens_reaches_model(isolated_board):
    watch, provider, api = make_watch(isolated_board.video, {
        "VIDEO_VISION_PROVIDER_ID": "video", "IMAGE_VISION_PROVIDER_ID": "images",
        "VISION_SEGMENT_MAX_TOKENS": 12000,
    }, reply(frame_text=[]))
    result = asyncio.run(watch._analyze_single_segment(
        str(isolated_board.video), {}, "none", "video", None, None, offset=0, length=30))
    assert result["mode"] == "frames"
    assert provider.await_args.kwargs["max_tokens"] == 12000
    api.assert_not_called()


def test_empty_then_invalid_json_falls_back_to_frames(isolated_board):
    watch, provider, api = make_watch(isolated_board.video, {
        "VIDEO_VISION_PROVIDER_ID": "video", "VIDEO_VISION_FORMAT": "openai",
        "IMAGE_VISION_PROVIDER_ID": "images",
    })
    provider.side_effect = [
        SimpleNamespace(completion_text=""),
        SimpleNamespace(completion_text="这不是 JSON"),
        SimpleNamespace(completion_text=reply(frame_text=[])),
    ]
    result = asyncio.run(watch._analyze_single_segment(
        str(isolated_board.video), {}, "openai", "video", None, None, offset=0, length=30))
    assert provider.await_count == 3
    assert result["mode"] == "frames"
    assert result["timeline"] == [(8, "坦克转动炮塔")]
    api.assert_not_called()


def test_astrbot_wait_for_timeout_marks_error_and_returns_none():
    async def scenario():
        async def never(**kwargs):
            await asyncio.Event().wait()

        host = SimpleNamespace(config={}, settings=Settings({}),
                               context=SimpleNamespace(llm_generate=never))
        vision = Vision(host)
        vision._vision_timeout_seconds = lambda: 0.01
        result = await vision._astrbot_multimodal_generate(
            "video", [{"type": "text", "text": "看这段视频"}])
        return result, get_call_diagnostic()

    result, detail = asyncio.run(scenario())
    assert result is None
    assert detail["error_kind"] == "timeout"
    assert "秒内没有完成" in detail["reason"]


def test_provider_timeout_does_not_retry_direct_read(isolated_board):
    video_calls = []

    async def dispatch(**kwargs):
        if kwargs["chat_provider_id"] == "video":
            video_calls.append(kwargs)
            await asyncio.Event().wait()
        return SimpleNamespace(completion_text=reply(frame_text=[]))

    watch, provider, api = make_watch(isolated_board.video, {
        "VIDEO_VISION_PROVIDER_ID": "video", "VIDEO_VISION_FORMAT": "openai",
        "IMAGE_VISION_PROVIDER_ID": "images",
    })
    provider.side_effect = dispatch
    watch.vision._vision_timeout_seconds = lambda: 0.01
    result = asyncio.run(watch._analyze_single_segment(
        str(isolated_board.video), {}, "openai", "video", None, None, offset=0, length=30))
    assert len(video_calls) == 1
    assert provider.await_count == 2
    assert result["mode"] == "frames"
    api.assert_not_called()


def test_frame_model_timeout_does_not_retry(isolated_board):
    calls = []

    async def dispatch(**kwargs):
        calls.append(kwargs["chat_provider_id"])
        if kwargs["chat_provider_id"] == "images":
            await asyncio.Event().wait()
        return SimpleNamespace(completion_text=reply(frame_text=[]))

    watch, provider, api = make_watch(isolated_board.video, {
        "VIDEO_VISION_PROVIDER_ID": "video", "VIDEO_VISION_FORMAT": "none",
        "IMAGE_VISION_PROVIDER_ID": "images",
    })
    provider.side_effect = dispatch
    watch.vision._vision_timeout_seconds = lambda: 0.01
    result = asyncio.run(watch._analyze_single_segment(
        str(isolated_board.video), {}, "none", "video", None, None, offset=0, length=30))
    assert result is None
    assert calls == ["images"]
    api.assert_not_called()


class _APITimeoutError(Exception):
    pass


class _APIConnectionError(Exception):
    pass


@pytest.mark.parametrize("error, expected", [
    (_APITimeoutError("Request timed out."), "timeout"),
    (_APIConnectionError("Connection error."), "network"),
])
def test_api_network_failures_mark_error_kind(error, expected):
    async def create(**kwargs):
        raise error

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))

    async def scenario():
        vision = Vision(SimpleNamespace(config={}, settings=Settings({})))
        result = await vision._vision_call(client, "model", [{"type": "text", "text": "看这段"}])
        return result, get_call_diagnostic()

    result, detail = asyncio.run(scenario())
    assert result is None
    assert detail["error_kind"] == expected
    assert detail["rejection"] == "other"
