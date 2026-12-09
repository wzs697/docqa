"""Function Calling 最小实现：模型决定是否调用 list_documents。"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request

from rag import DEEPSEEK_CHAT_URL, DEFAULT_MODEL

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "list_documents",
            "description": "列出当前知识库中已导入的文档及其切块数量",
            "parameters": {
                "type": "object",
                "properties": {},
                "required": [],
            },
        },
    }
]


def _post_chat(messages: list[dict], tools: list[dict] | None = None) -> dict:
    api_key = os.getenv("DEEPSEEK_API_KEY")
    if not api_key:
        raise RuntimeError("没有配置 DEEPSEEK_API_KEY")

    payload = {
        "model": os.getenv("DEEPSEEK_MODEL", DEFAULT_MODEL),
        "messages": messages,
        "temperature": 0.2,
        "stream": False,
        "thinking": {"type": "disabled"},
    }
    if tools:
        payload["tools"] = tools

    request = urllib.request.Request(
        DEEPSEEK_CHAT_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"DeepSeek 返回 HTTP {exc.code}: {detail}") from exc


def execute_tool(name: str, pipeline) -> str:
    """真正执行工具函数；模型只负责提出调用请求。"""
    if name == "list_documents":
        return json.dumps(pipeline.list_documents(), ensure_ascii=False)
    return json.dumps({"error": f"未知工具：{name}"}, ensure_ascii=False)


def chat_with_tools(question: str, pipeline) -> dict:
    """两轮调用：先让模型选工具，再把工具结果回填给模型。"""
    messages = [{"role": "user", "content": question}]
    first = _post_chat(messages, tools=TOOLS)
    message = first["choices"][0]["message"]
    tool_calls = message.get("tool_calls") or []

    if not tool_calls:
        return {
            "answer": message.get("content", "").strip(),
            "tool_calls": [],
            "tool_results": [],
        }

    messages.append(
        {
            "role": "assistant",
            "content": message.get("content") or "",
            "tool_calls": tool_calls,
        }
    )

    names: list[str] = []
    results: list[str] = []
    for call in tool_calls:
        name = call["function"]["name"]
        names.append(name)
        result = execute_tool(name, pipeline)
        results.append(result)
        messages.append(
            {
                "role": "tool",
                "tool_call_id": call.get("id", "call_0"),
                "content": result,
            }
        )

    second = _post_chat(messages)
    answer = second["choices"][0]["message"]["content"].strip()
    return {"answer": answer, "tool_calls": names, "tool_results": results}
