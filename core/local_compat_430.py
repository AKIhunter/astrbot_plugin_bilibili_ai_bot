"""AstrBot 4.30 本地兼容层：cron 唤醒、内置工具注册表与 MCP 工具名。

只处理 4.30 相对 4.29 的三个差异：

1. cron 从“只交给主 Agent”改为 ``AgentWakeupEvent`` 进入插件事件队列；
2. ``FunctionToolManager`` 不再提供 ``is_builtin_tool`` / ``iter_builtin_tools``；
3. MCP 工具名统一为 ``mcp__<server>__<tool>``。

上游如果已适配，可以整体删除本文件并还原 ``main.py``、``core/web/tools_page.py``
的调用点。
"""

from __future__ import annotations


def _get_extra(event, key):
    """安全读取事件 extra。"""
    getter = getattr(event, "get_extra", None)
    if not callable(getter):
        return None
    try:
        return getter(key)
    except Exception:
        return None


def is_cron_wakeup(event) -> bool:
    """判断事件是否来自 cron 唤醒（兼容 4.29 extra 与 4.30 AgentWakeupEvent）。"""
    if event is None:
        return False
    if _get_extra(event, "cron_job"):
        return True
    if getattr(event, "source", None) != "cron":
        return False
    if getattr(event, "event_kind", "") == "agent_wakeup":
        return True
    return type(event).__name__ == "AgentWakeupEvent"


def is_builtin_tool(manager, name) -> bool:
    """判断工具是否 AstrBot 内置工具。

    4.29 走 ``FunctionToolManager.is_builtin_tool``；4.30 已移除该注册表方法，
    内置工具也不在插件工具列表中，因此回退为 False。
    """
    checker = getattr(manager, "is_builtin_tool", None)
    if not callable(checker):
        return False
    try:
        return bool(checker(name))
    except Exception:
        return False


def iter_builtin_tools(manager):
    """返回内置工具列表；4.30 没有该接口时返回空列表。"""
    iterator = getattr(manager, "iter_builtin_tools", None)
    if not callable(iterator):
        return []
    try:
        return list(iterator())
    except Exception:
        return []


def mcp_server_name(tool) -> str:
    """读取 MCP 工具所属服务名。

    优先用 4.29/4.30 都保留的 ``mcp_server_name`` 属性；没有时从 4.30 的
    ``mcp__<server>__<tool>`` 名称中解析，避免旧代码按老命名判断失败。
    """
    name = getattr(tool, "mcp_server_name", "")
    if name:
        return str(name)
    tool_name = str(getattr(tool, "name", "") or "")
    if tool_name.startswith("mcp__"):
        parts = tool_name.split("__", 2)
        if len(parts) >= 2 and parts[1]:
            return parts[1]
    return ""
