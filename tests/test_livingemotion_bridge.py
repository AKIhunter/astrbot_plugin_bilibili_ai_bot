"""BiliBot → LE 极简事件桥：只报评价结果，失败不碰主流程。"""
import asyncio
import json
import types
import unittest
from unittest.mock import AsyncMock, patch

from core.server_ext import livingemotion_bridge as bridge
from test_video_diagnostics import EvaluationBot
from test_video_evaluation import payload


class PublicAPI:
    api_version = 1

    def __init__(self):
        self.calls = []
        self.caps = {
            "api_version": 1, "status": "ok", "instance_id": "le-test",
            "operations": ["resolve_producer_context", "ingest_event"],
            "scene_kinds": ["private"],
        }

    async def get_capabilities(self):
        return dict(self.caps)

    async def resolve_producer_context(self, source):
        scope = {key: value for key, value in source.items()
                 if key not in {"producer", "bot_account"}}
        scope.update(
            instance_id="le-test", bot_id="bot-id", identity_revision="source",
            route=None, audience=[source["account_id"]],
        )
        return {"api_version": 1, "status": "ok", "data": scope}

    async def ingest_event(self, event):
        self.calls.append(event)
        return {"api_version": 1, "status": "accepted", "reason_code": "committed"}


def plugin(api):
    metadata = types.SimpleNamespace(
        activated=True, star_cls=types.SimpleNamespace(api=api))
    return types.SimpleNamespace(
        config={"DEDE_USER_ID": "900", "CUSTOM_SYSTEM_PROMPT": ""},
        context=types.SimpleNamespace(
            get_registered_star=lambda name: metadata
            if name == bridge.LIVINGEMOTION_PLUGIN else None,
            persona_manager=types.SimpleNamespace(
                get_default_persona_v3=AsyncMock(
                    return_value={"name": "persona-1", "prompt": "synthetic"})),
        ),
    )


def video(**changes):
    value = {"bvid": "BV1xx", "title": "示例视频", "desc": "完整视频内容不要上报"}
    value.update(changes)
    return value


class BridgeReportTests(unittest.IsolatedAsyncioTestCase):
    async def report(self, evaluation, info=None):
        api = PublicAPI()
        await bridge._report(plugin(api), evaluation, info or video())
        return api

    async def test_high_score_maps_to_joy_and_keeps_summary_short(self):
        api = await self.report({"score": 8.6, "mood": "感动", "review": "完整视频内容"})
        event = api.calls[0]
        self.assertEqual(event["producer"], "bilibot")
        self.assertEqual(event["event_type"], "video_evaluated")
        self.assertEqual(event["actor_role"], "bot")
        self.assertEqual(event["actor_id"], "bot-id")
        self.assertEqual(event["signals"], ["joy"])
        self.assertGreaterEqual(event["confidence"], 0.6)
        self.assertIn("8.6", event["body"])
        self.assertNotIn("完整视频内容", event["body"])
        self.assertNotIn("BV1xx", event["body"])
        self.assertEqual(event["context"]["scene_kind"], "private")

    async def test_low_score_maps_to_disappointment(self):
        api = await self.report({"score": 2.0, "mood": "无聊"})
        self.assertEqual(api.calls[0]["signals"], ["disappointment"])
        self.assertGreater(api.calls[0]["confidence"], 0.6)

    async def test_middle_score_stays_neutral(self):
        api = await self.report({"score": 5.5, "mood": "平静"})
        self.assertEqual(api.calls[0]["signals"], ["interaction"])
        self.assertAlmostEqual(api.calls[0]["confidence"], 0.2)

    async def test_missing_bot_account_or_bvid_only_logs(self):
        api = PublicAPI()
        bot = plugin(api)
        bot.config["DEDE_USER_ID"] = ""
        self.assertIsNone(await bridge._report(bot, {"score": 8}, video()))
        self.assertEqual(api.calls, [])
        self.assertIsNone(await bridge._report(plugin(api), {"score": 8}, {"title": "无ID"}))
        self.assertEqual(api.calls, [])

    async def test_failed_ingest_never_raises(self):
        api = PublicAPI()
        api.ingest_event = AsyncMock(side_effect=RuntimeError("LE unavailable"))
        self.assertIsNone(await bridge._report(plugin(api), {"score": 8}, video()))

    async def test_report_schedules_in_background(self):
        api = PublicAPI()
        bridge.report_video_evaluated(plugin(api), {"score": 9}, video())
        tasks = list(bridge._TASKS)
        await asyncio.gather(*tasks)
        self.assertEqual(len(api.calls), 1)


class EvaluationIntegrationTests(unittest.IsolatedAsyncioTestCase):
    async def test_successful_evaluation_reports_once(self):
        bot = EvaluationBot()
        bot.response(json.dumps(payload(), ensure_ascii=False))
        with patch("core.server_ext.livingemotion_bridge.report_video_evaluated") as report:
            evaluation = await bot.video_evaluate._evaluate_video(
                {"bvid": "BV1xx", "title": "示例"}, "content")
        self.assertEqual(evaluation["score"], 8.6)
        report.assert_called_once()
        host, reported, info = report.call_args.args
        self.assertIs(host, bot)
        self.assertEqual(reported["score"], 8.6)
        self.assertEqual(info["bvid"], "BV1xx")

    async def test_failed_evaluation_does_not_report(self):
        bot = EvaluationBot()
        bot.response("not json")
        with patch("core.server_ext.livingemotion_bridge.report_video_evaluated") as report:
            evaluation = await bot.video_evaluate._evaluate_video(
                {"bvid": "BV1xx", "title": "示例"}, "content")
        self.assertIsNone(evaluation)
        report.assert_not_called()
