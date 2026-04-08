import pytest

from gdpval_bench.token_tracker import TokenTracker, record_llm_event, set_call_source, reset_call_source
from openspace.llm.client import LLMClient


def test_convert_messages_for_anthropic_keeps_leading_system_and_rewrites_midstream_system():
    messages = [
        {"role": "system", "content": "global policy"},
        {"role": "user", "content": "first request"},
        {"role": "system", "content": "iteration guidance"},
        {
            "role": "assistant",
            "content": "calling tool",
            "tool_calls": [
                {
                    "id": "toolu_1",
                    "type": "function",
                    "function": {"name": "read_file", "arguments": '{"path": "a.txt"}'},
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "toolu_1",
            "name": "read_file",
            "content": "file contents",
        },
    ]

    api_messages, system = LLMClient._convert_messages_for_api(messages)

    assert system == "global policy"
    assert api_messages[0]["role"] == "user"
    assert "first request" in api_messages[0]["content"][0]["text"]
    assert api_messages[1]["role"] == "user"
    assert "iteration guidance" in api_messages[1]["content"][0]["text"]
    assert api_messages[2]["role"] == "assistant"
    assert any(block["type"] == "tool_use" for block in api_messages[2]["content"])
    assert api_messages[3]["role"] == "user"
    assert api_messages[3]["content"][0]["type"] == "tool_result"
    assert api_messages[3]["content"][0]["tool_use_id"] == "toolu_1"


def test_build_request_kwargs_normalizes_model_and_tool_choice():
    client = LLMClient(model="anthropic/claude-sonnet-4-5")

    request = client._build_request_kwargs(
        model="anthropic/claude-sonnet-4-5",
        messages=[{"role": "user", "content": "hello"}],
        tools=[{"name": "echo", "description": "Echo", "input_schema": {"type": "object", "properties": {}}}],
        tool_choice={"function": {"name": "echo"}},
        enable_thinking=False,
    )

    assert request["model"] == "claude-sonnet-4-5"
    assert request["tool_choice"] == {"type": "tool", "name": "echo"}
    assert request["messages"][0]["role"] == "user"


def test_token_tracker_records_manual_llm_events():
    tracker = TokenTracker(record_details=True)
    tracker.start()
    token = set_call_source("summarizer")
    try:
        record_llm_event(
            model="claude-sonnet-4-5",
            prompt_tokens=11,
            completion_tokens=7,
            total_tokens=18,
            cost=0.0,
            timestamp=123.456,
        )
    finally:
        reset_call_source(token)

    stats = tracker.stop()

    assert stats.prompt_tokens == 11
    assert stats.completion_tokens == 7
    assert stats.total_tokens == 18
    assert stats.llm_calls == 1
    assert stats.agent_llm_calls == 0
    assert stats.call_details[0]["source"] == "summarizer"
    assert stats.call_details[0]["timestamp"] == 123.456


@pytest.mark.asyncio
async def test_complete_rejects_non_claude_models_before_network():
    client = LLMClient(model="openai/gpt-4o")

    with pytest.raises(ValueError, match="Direct Claude client only supports Claude models"):
        await client.complete("hello", execute_tools=False)
