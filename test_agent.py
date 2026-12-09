"""Function Calling 自检：用模拟响应验证两轮调用，不依赖真实 API。"""

import agent


class FakePipeline:
    def list_documents(self):
        return [{"source": "guide.md", "chunks": 2}]


def test_chat_with_tools_runs_two_rounds(monkeypatch) -> None:
    calls = []

    def fake_post(messages, tools=None):
        calls.append({"messages": messages, "tools": tools})
        if len(calls) == 1:
            return {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "call_1",
                                    "type": "function",
                                    "function": {
                                        "name": "list_documents",
                                        "arguments": "{}",
                                    },
                                }
                            ],
                        }
                    }
                ]
            }
        return {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": "当前有 1 个文档。",
                        "tool_calls": [],
                    }
                }
            ]
        }

    monkeypatch.setattr(agent, "_post_chat", fake_post)
    result = agent.chat_with_tools("有哪些文档？", FakePipeline())

    assert result["tool_calls"] == ["list_documents"]
    assert "guide.md" in result["tool_results"][0]
    assert "1 个文档" in result["answer"]
    assert len(calls) == 2
    assert calls[0]["tools"] == agent.TOOLS
    assert calls[1]["tools"] is None
