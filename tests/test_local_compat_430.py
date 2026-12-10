"""最小回归：BiliBot 的 4.30 cron / 内置工具 / MCP 工具名兼容。"""

from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path

COMPAT_PATH = Path(__file__).resolve().parents[1] / "core" / "local_compat_430.py"
_SPEC = importlib.util.spec_from_file_location("bilibili_local_compat_430", COMPAT_PATH)
compat = importlib.util.module_from_spec(_SPEC)
assert _SPEC and _SPEC.loader
_SPEC.loader.exec_module(compat)


class PlainEvent:
    """普通群聊/私聊消息。"""


class AgentWakeupEvent:
    """4.30 AgentWakeupEvent 形态。"""

    event_kind = "agent_wakeup"

    def __init__(self, source="cron"):
        self.source = source
        self._extra = {}

    def get_extra(self, key=None, default=None):
        return self._extra.get(key, default)


class LegacyCronEvent:
    """4.29 cron_job extra 形态。"""

    def __init__(self):
        self._extra = {"cron_job": {"id": "job-1"}}

    def get_extra(self, key=None, default=None):
        return self._extra.get(key, default)


class ToolManager429:
    def is_builtin_tool(self, name):
        return name == "send_message_to_user"

    def iter_builtin_tools(self):
        return [Tool(name="send_message_to_user")]


class ToolManager430:
    """4.30 已移除内置工具注册表方法。"""


class ToolManagerBroken:
    def is_builtin_tool(self, name):
        raise RuntimeError("boom")

    def iter_builtin_tools(self):
        raise RuntimeError("boom")


class Tool:
    def __init__(self, name="", mcp_server_name=""):
        self.name = name
        self.mcp_server_name = mcp_server_name


class CronAndToolCompatTests(unittest.TestCase):
    def test_agent_wakeup_cron(self):
        self.assertTrue(compat.is_cron_wakeup(AgentWakeupEvent(source="cron")))

    def test_agent_wakeup_plugin(self):
        self.assertFalse(compat.is_cron_wakeup(AgentWakeupEvent(source="plugin")))

    def test_legacy_cron_extra(self):
        self.assertTrue(compat.is_cron_wakeup(LegacyCronEvent()))

    def test_plain_event(self):
        self.assertFalse(compat.is_cron_wakeup(PlainEvent()))

    def test_builtin_tool_on_429(self):
        self.assertTrue(compat.is_builtin_tool(ToolManager429(), "send_message_to_user"))
        self.assertFalse(compat.is_builtin_tool(ToolManager429(), "watch_video"))

    def test_builtin_tool_on_430_returns_false(self):
        self.assertFalse(compat.is_builtin_tool(ToolManager430(), "send_message_to_user"))

    def test_builtin_tool_failure_is_swallowed(self):
        self.assertFalse(compat.is_builtin_tool(ToolManagerBroken(), "x"))

    def test_iter_builtin_tools_on_429(self):
        tools = compat.iter_builtin_tools(ToolManager429())
        self.assertEqual([tool.name for tool in tools], ["send_message_to_user"])

    def test_iter_builtin_tools_on_430_is_empty(self):
        self.assertEqual(compat.iter_builtin_tools(ToolManager430()), [])

    def test_iter_builtin_tools_failure_is_empty(self):
        self.assertEqual(compat.iter_builtin_tools(ToolManagerBroken()), [])

    def test_mcp_server_name_prefers_attribute(self):
        tool = Tool(name="whatever", mcp_server_name="doc-render")
        self.assertEqual(compat.mcp_server_name(tool), "doc-render")

    def test_mcp_server_name_from_430_prefix(self):
        tool = Tool(name="mcp__doc-render__render_doc")
        self.assertEqual(compat.mcp_server_name(tool), "doc-render")

    def test_mcp_server_name_for_normal_tool(self):
        self.assertEqual(compat.mcp_server_name(Tool(name="watch_video")), "")


if __name__ == "__main__":
    unittest.main(verbosity=2)
