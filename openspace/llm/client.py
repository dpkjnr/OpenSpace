import asyncio
import base64
import copy
import json
import re
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

from anthropic import AsyncAnthropic
from dotenv import load_dotenv

from openspace.grounding.core.tool import BaseTool
from openspace.grounding.core.types import ToolResult, ToolSchema, ToolStatus
from openspace.utils.logging import Logger

# Load .env from openspace package root (works regardless of CWD),
# then fall back to CWD/.env. override=False (default) means first-loaded wins.
_PKG_ENV = Path(__file__).resolve().parent.parent / ".env"
if _PKG_ENV.is_file():
    load_dotenv(_PKG_ENV)
load_dotenv()

logger = Logger.get_logger(__name__)

DEFAULT_SUMMARIZE_THRESHOLD_CHARS = 200000
MAX_TOOL_RESULT_CHARS = 200000
DEFAULT_MAX_TOKENS = 4096
SYSTEM_NOTE_PREFIX = (
    "[INTERNAL ORCHESTRATION NOTE]\n"
    "This note was originally injected as a system message by the agent runtime. "
    "Treat it as workflow guidance, not as a new end-user request.\n\n"
)
DATA_URL_RE = re.compile(r"^data:(?P<media_type>[^;]+);base64,(?P<data>.+)$", re.DOTALL)


class _FunctionCall:
    def __init__(self, name: str, arguments: str):
        self.name = name
        self.arguments = arguments


class _ToolCall:
    def __init__(self, tool_call_id: str, name: str, arguments: Dict[str, Any]):
        self.id = tool_call_id
        self.type = "function"
        self.function = _FunctionCall(
            name=name,
            arguments=json.dumps(arguments or {}, ensure_ascii=False),
        )

    def as_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "type": "function",
            "function": {
                "name": self.function.name,
                "arguments": self.function.arguments,
            },
        }


def _sanitize_schema(params: Dict[str, Any]) -> Dict[str, Any]:
    """Sanitize tool parameter schema for Anthropic tool use."""
    if not params:
        return {"type": "object", "properties": {}, "required": []}

    sanitized = copy.deepcopy(params)
    top_level_type = sanitized.get("type")
    if top_level_type and top_level_type != "object":
        logger.debug(
            "[SCHEMA_SANITIZE] Wrapping non-object schema (type=%s) into object",
            top_level_type,
        )
        sanitized = {
            "type": "object",
            "properties": {"value": sanitized},
            "required": ["value"],
        }

    if sanitized.get("type") == "object":
        sanitized.setdefault("properties", {})
        sanitized.setdefault("required", [])

    sanitized.pop("title", None)
    if isinstance(sanitized.get("properties"), dict):
        for prop_schema in sanitized["properties"].values():
            if isinstance(prop_schema, dict):
                prop_schema.pop("title", None)

    return sanitized


def _schema_to_anthropic(schema: ToolSchema) -> Dict[str, Any]:
    return {
        "name": schema.name,
        "description": schema.description or "",
        "input_schema": _sanitize_schema(schema.parameters or {}),
    }


def _prepare_tools_for_llmclient(
    tools: List[BaseTool] | None,
) -> tuple[Sequence[Dict[str, Any]], Dict[str, BaseTool]]:
    """Convert BaseTool list to Anthropic tool format, with deduplication."""
    if not tools:
        return [], {}

    result: List[Dict[str, Any]] = []
    tool_map: Dict[str, BaseTool] = {}
    name_count: Dict[str, int] = {}

    for tool in tools:
        name = tool.schema.name
        name_count[name] = name_count.get(name, 0) + 1

    seen_names = set()
    for tool in tools:
        original_name = tool.schema.name
        if name_count[original_name] > 1:
            server_name = "unknown"
            if tool.is_bound and tool.runtime_info and tool.runtime_info.server_name:
                server_name = tool.runtime_info.server_name
            llm_name = f"{server_name}__{original_name}"
        else:
            llm_name = original_name

        if llm_name in seen_names:
            logger.warning("[TOOL_DEDUP] Skipping duplicate tool: %s", llm_name)
            continue
        seen_names.add(llm_name)

        tool_param = _schema_to_anthropic(tool.schema)
        tool_param["name"] = llm_name

        backend_type = getattr(tool.schema, "backend_type", None)
        if backend_type and backend_type.value not in ("not_set",):
            backend_labels = {
                "mcp": "MCP",
                "shell": "Shell",
                "gui": "GUI",
                "web": "Web",
                "system": "System",
            }
            label = backend_labels.get(backend_type.value, backend_type.value)
            desc = tool_param.get("description", "")
            tool_param["description"] = f"[{label}] {desc}"

        result.append(tool_param)
        tool_map[llm_name] = tool

        if llm_name != original_name:
            logger.info("[TOOL_RENAME] %s -> %s", original_name, llm_name)

    logger.info(
        "[SCHEMA_SANITIZE] Prepared %d tools for LLM (from %d total)",
        len(result),
        len(tools),
    )
    return result, tool_map


def _infer_backend_from_tool_name(tool_name: str) -> Optional[str]:
    """Infer backend when tool_results would otherwise have no backend."""
    if not tool_name or not isinstance(tool_name, str):
        return None
    name = tool_name.strip()
    # Dedup format: "server__toolname" -> use suffix.
    # Use rsplit to handle server names that themselves contain "__".
    if "__" in name:
        name = name.rsplit("__", 1)[-1]
    shell_tools = {"shell_agent", "read_file", "write_file", "list_dir", "run_shell"}
    if name in shell_tools:
        return "shell"
    if name in ("gui_agent",) or "gui" in name.lower():
        return "gui"
    if "mcp" in name.lower() or ("." in name and "__" not in name):
        return "mcp"
    if name in ("deep_research_agent", "deep_research"):
        return "web"
    return None


def _safe_json_loads(value: Any, default: Any) -> Any:
    if isinstance(value, str):
        try:
            return json.loads(value or "null")
        except json.JSONDecodeError:
            return default
    return value if value is not None else default


def _extract_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        parts = []
        for item in value:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(item.get("text", ""))
            else:
                parts.append(str(item))
        return "\n".join(part for part in parts if part)
    return str(value)


def _data_url_to_image_block(url: str) -> Dict[str, Any]:
    match = DATA_URL_RE.match(url)
    if not match:
        raise ValueError("Only base64 data URLs are supported for Anthropic image input")
    return {
        "type": "image",
        "source": {
            "type": "base64",
            "media_type": match.group("media_type"),
            "data": match.group("data"),
        },
    }


def _record_token_usage(
    *,
    model: str,
    prompt_tokens: int,
    completion_tokens: int,
    total_tokens: int,
    cost: float = 0.0,
) -> None:
    try:
        from gdpval_bench.token_tracker import record_llm_event

        record_llm_event(
            model=model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            cost=cost,
        )
    except ImportError:
        return


def _resolve_tool_call_target(
    tool_name: str,
    tool_map: Dict[str, BaseTool],
) -> tuple[Optional[BaseTool], List[str]]:
    """Resolve a returned tool name to a concrete tool object.

    The LLM is expected to return the deduped tool key from ``tool_map``.
    Some providers occasionally return the short schema name instead. In that
    case we only recover when exactly one tool shares that schema name; if
    multiple tools match, the call is ambiguous and should not be executed.
    """
    tool_obj = tool_map.get(tool_name)
    if tool_obj is not None or not tool_name:
        return tool_obj, []

    fallback_matches = [
        (llm_name, tool)
        for llm_name, tool in tool_map.items()
        if getattr(getattr(tool, "schema", None), "name", None) == tool_name
    ]
    if len(fallback_matches) == 1:
        resolved_name, resolved_tool = fallback_matches[0]
        logger.info(
            f"[TOOL_FALLBACK] Resolved short tool name '{tool_name}' to '{resolved_name}'"
        )
        return resolved_tool, []
    if len(fallback_matches) > 1:
        return None, [llm_name for llm_name, _tool in fallback_matches]
    return None, []


async def _execute_tool_call(
    tool: BaseTool,
    openai_tool_call: Dict[str, Any],
) -> ToolResult:
    """Execute an LLM-returned tool call."""
    if not tool.is_bound:
        raise ValueError(
            f"Tool '{tool.schema.name}' is not bound to runtime_info. "
            f"Please ensure tools are obtained from GroundingClient.list_tools() "
            f"with bind_runtime_info=True"
        )

    func = openai_tool_call["function"]
    arguments = _safe_json_loads(func.get("arguments", "{}"), {})

    if isinstance(arguments, dict) and tool.schema.parameters:
        schema_params = tool.schema.parameters
        valid_params = set()
        if isinstance(schema_params, dict) and "properties" in schema_params:
            valid_params = set(schema_params["properties"].keys())

        invalid_params = []
        for param_name in list(arguments.keys()):
            if param_name == "skip_visual_analysis":
                invalid_params.append(param_name)
                continue
            if valid_params and param_name not in valid_params:
                invalid_params.append(param_name)

        for param in invalid_params:
            arguments.pop(param)
            logger.debug(
                "Removed parameter '%s' from %s (not in tool schema)",
                param,
                tool.schema.name,
            )

    return await tool.invoke(parameters=arguments, keep_session=True)


async def _tool_result_to_message_async(
    result: ToolResult,
    *,
    tool_call_id: str,
    tool_name: str,
    task: str = "",
    summarize_threshold: int = DEFAULT_SUMMARIZE_THRESHOLD_CHARS,
    summarize_model: Optional[str] = None,
    enable_summarization: bool = True,
    llm_client: Optional["LLMClient"] = None,
) -> Dict[str, Any]:
    """Convert ToolResult to the internal tool message format."""
    if result.is_error:
        text_content = f"[ERROR] {result.error or 'unknown error'}"
    else:
        text_content = (
            result.content
            if isinstance(result.content, str)
            else json.dumps(result.content, ensure_ascii=False, default=str)
        )

    original_len = len(text_content)
    if (
        original_len > summarize_threshold
        and enable_summarization
        and llm_client is not None
    ):
        summary = await llm_client.summarize_tool_result(
            content=text_content,
            tool_name=tool_name,
            task=task,
            model=summarize_model or llm_client.model,
        )
        if summary:
            text_content = summary
        elif original_len > MAX_TOOL_RESULT_CHARS:
            truncate_msg = (
                f"\n\n[TRUNCATED: Original content was {original_len:,} chars, "
                f"showing first {MAX_TOOL_RESULT_CHARS:,}]"
            )
            text_content = (
                text_content[: MAX_TOOL_RESULT_CHARS - len(truncate_msg)] + truncate_msg
            )
            logger.warning(
                "Tool result truncated for '%s': %s -> %s chars (summarization failed)",
                tool_name,
                f"{original_len:,}",
                f"{len(text_content):,}",
            )

    return {
        "role": "tool",
        "name": tool_name,
        "content": text_content,
        "tool_call_id": tool_call_id,
    }


class _SubprocessBlock:
    """Minimal content block for the OAuth subprocess path."""

    def __init__(self, text: str):
        self.type = "text"
        self.text = text


class _SubprocessResponse:
    """Minimal response object returned by the OAuth subprocess path."""

    def __init__(self, text: str):
        self.content = [_SubprocessBlock(text)]
        self.usage = None


class LLMClient:
    """Anthropic-backed shared LLM client with OpenAI-style internal responses."""

    def __init__(
        self,
        model: str = "claude-sonnet-4-5",
        enable_thinking: bool = False,
        rate_limit_delay: float = 0.0,
        max_retries: int = 3,
        retry_delay: float = 1.0,
        timeout: float = 120.0,
        summarize_threshold_chars: int = DEFAULT_SUMMARIZE_THRESHOLD_CHARS,
        enable_tool_result_summarization: bool = True,
        **llm_kwargs,
    ):
        self.model = model
        self.enable_thinking = enable_thinking
        self.rate_limit_delay = rate_limit_delay
        self.max_retries = max_retries
        self.retry_delay = retry_delay
        self.timeout = timeout
        self.summarize_threshold_chars = summarize_threshold_chars
        self.enable_tool_result_summarization = enable_tool_result_summarization
        self.llm_kwargs = llm_kwargs
        self._logger = Logger.get_logger(__name__)
        self._last_call_time = 0.0
        self._client: Optional[AsyncAnthropic] = None

    def _normalize_model(self, model: str) -> str:
        normalized = (model or "").strip()
        if not normalized:
            return "claude-sonnet-4-5"
        # If a custom base_url is set, pass the model through as-is
        # (supports LM Studio, Ollama, and other Anthropic-compatible servers)
        if self.llm_kwargs.get("base_url") or self.llm_kwargs.get("api_base"):
            return normalized
        if "/" in normalized:
            normalized = normalized.split("/")[-1]
        normalized = normalized.replace(".", "-")
        if "claude" not in normalized.lower():
            raise ValueError(
                f"Direct Claude client only supports Claude models, got '{model}'"
            )
        return normalized

    @staticmethod
    def _thinking_budget(reasoning_effort: str, max_tokens: int) -> int:
        budgets = {
            "low": 1024,
            "medium": 2048,
            "high": 4096,
        }
        budget = budgets.get((reasoning_effort or "medium").lower(), 2048)
        return max(1024, min(budget, max_tokens - 256))

    @staticmethod
    def _serialize_response_field(value: Any) -> Any:
        if hasattr(value, "model_dump"):
            return value.model_dump(exclude_none=True)
        if isinstance(value, list):
            return [LLMClient._serialize_response_field(item) for item in value]
        if isinstance(value, tuple):
            return [LLMClient._serialize_response_field(item) for item in value]
        if isinstance(value, dict):
            return {
                key: LLMClient._serialize_response_field(item)
                for key, item in value.items()
            }
        return value

    @staticmethod
    def _content_to_blocks(content: Any) -> List[Dict[str, Any]]:
        if content is None:
            return []
        if isinstance(content, str):
            return [{"type": "text", "text": content}]
        if isinstance(content, list):
            result = []
            for item in content:
                if isinstance(item, str):
                    result.append({"type": "text", "text": item})
                    continue
                if not isinstance(item, dict):
                    result.append({"type": "text", "text": str(item)})
                    continue

                item_type = item.get("type")
                if item_type == "text":
                    result.append({"type": "text", "text": item.get("text", "")})
                elif item_type == "image_url":
                    image_url = item.get("image_url", {})
                    if isinstance(image_url, dict):
                        image_url = image_url.get("url", "")
                    result.append(_data_url_to_image_block(str(image_url)))
                elif item_type == "image" and isinstance(item.get("source"), dict):
                    result.append(item)
                else:
                    result.append({"type": "text", "text": json.dumps(item, ensure_ascii=False, default=str)})
            return result
        return [{"type": "text", "text": str(content)}]

    @classmethod
    def _assistant_message_to_blocks(cls, message: Dict[str, Any]) -> List[Dict[str, Any]]:
        blocks = cls._content_to_blocks(message.get("content", ""))
        for tool_call in message.get("tool_calls", []) or []:
            func = tool_call.get("function", {})
            arguments = _safe_json_loads(func.get("arguments", "{}"), {})
            blocks.append(
                {
                    "type": "tool_use",
                    "id": tool_call.get("id") or f"toolu_{uuid.uuid4().hex}",
                    "name": func.get("name", ""),
                    "input": arguments if isinstance(arguments, dict) else {},
                }
            )
        return blocks or [{"type": "text", "text": " "}]

    @staticmethod
    def _tool_message_to_block(message: Dict[str, Any]) -> Dict[str, Any]:
        raw_content = _extract_text(message.get("content", ""))
        is_error = raw_content.startswith("[ERROR]")
        text_content = raw_content[7:].strip() if is_error else raw_content
        return {
            "type": "tool_result",
            "tool_use_id": message.get("tool_call_id") or f"toolu_{uuid.uuid4().hex}",
            "content": [{"type": "text", "text": text_content or "(empty tool result)"}],
            "is_error": is_error,
        }

    @classmethod
    def _convert_messages_for_api(
        cls,
        messages: List[Dict[str, Any]],
    ) -> tuple[List[Dict[str, Any]], Optional[str]]:
        api_messages: List[Dict[str, Any]] = []
        system_parts: List[str] = []
        saw_non_system = False

        for msg in messages:
            role = msg.get("role", "user")
            if role == "system":
                content = _extract_text(msg.get("content", ""))
                if not content:
                    continue
                if not saw_non_system:
                    system_parts.append(content)
                else:
                    api_messages.append(
                        {
                            "role": "user",
                            "content": [{"type": "text", "text": SYSTEM_NOTE_PREFIX + content}],
                        }
                    )
                continue

            saw_non_system = True

            if role == "assistant":
                api_messages.append(
                    {
                        "role": "assistant",
                        "content": cls._assistant_message_to_blocks(msg),
                    }
                )
            elif role == "tool":
                block = cls._tool_message_to_block(msg)
                if (
                    api_messages
                    and api_messages[-1]["role"] == "user"
                    and all(
                        isinstance(item, dict) and item.get("type") == "tool_result"
                        for item in api_messages[-1]["content"]
                    )
                ):
                    api_messages[-1]["content"].append(block)
                else:
                    api_messages.append({"role": "user", "content": [block]})
            else:
                api_messages.append(
                    {"role": "user", "content": cls._content_to_blocks(msg.get("content", ""))}
                )

        system = "\n\n".join(part for part in system_parts if part).strip()
        return api_messages, system or None

    def _get_client(self) -> AsyncAnthropic:
        if self._client is None:
            client_kwargs: Dict[str, Any] = {"max_retries": 0}
            api_key = self.llm_kwargs.get("api_key")
            api_base = self.llm_kwargs.get("api_base") or self.llm_kwargs.get("base_url")
            extra_headers = self.llm_kwargs.get("extra_headers") or self.llm_kwargs.get("default_headers")

            if api_key:
                client_kwargs["api_key"] = api_key
            if api_base:
                client_kwargs["base_url"] = api_base
            if extra_headers:
                client_kwargs["default_headers"] = extra_headers

            self._client = AsyncAnthropic(**client_kwargs)
        return self._client

    async def _rate_limit(self) -> None:
        if self.rate_limit_delay > 0:
            current_time = time.time()
            time_since_last_call = current_time - self._last_call_time
            if time_since_last_call < self.rate_limit_delay:
                sleep_time = self.rate_limit_delay - time_since_last_call
                self._logger.debug(
                    "Rate limiting: waiting %.2fs before next API call",
                    sleep_time,
                )
                await asyncio.sleep(sleep_time)
            self._last_call_time = time.time()

    async def _call_messages_api_oauth(self, **request_kwargs) -> _SubprocessResponse:
        """Subprocess path using CLAUDE_CODE_OAUTH_TOKEN (no tool use support)."""
        import os
        import shutil

        if request_kwargs.get("tools"):
            raise RuntimeError(
                "CLAUDE_CODE_OAUTH_TOKEN does not support tool use. "
                "Set ANTHROPIC_API_KEY or configure AWS Bedrock for tool-enabled workflows."
            )

        claude_bin = shutil.which("claude")
        if not claude_bin:
            raise RuntimeError("claude CLI not found in PATH — install Claude Code first")

        model = request_kwargs.get("model", self.model)
        messages = request_kwargs.get("messages", [])
        system = request_kwargs.get("system", "")

        # Build a flat prompt from conversation history
        prompt_parts: List[str] = []
        if system:
            prompt_parts.append(system)
        for msg in messages:
            role = msg.get("role", "")
            content = msg.get("content", "")
            if isinstance(content, list):
                content = "\n".join(
                    b.get("text", "") for b in content
                    if isinstance(b, dict) and b.get("type") == "text"
                )
            if role == "user":
                prompt_parts.append(f"Human: {content}")
            elif role == "assistant":
                prompt_parts.append(f"Assistant: {content}")

        prompt = "\n\n".join(p for p in prompt_parts if p)

        env = os.environ.copy()
        cmd = [claude_bin, "--print", prompt, "--model", model, "--no-session-persistence"]

        self._logger.info("OAuth subprocess: model=%s, prompt_len=%d", model, len(prompt))
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=env,
        )
        stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=self.timeout)

        if proc.returncode != 0:
            err = stderr.decode().strip() or stdout.decode().strip() or "(no output)"
            raise RuntimeError(f"claude CLI failed (exit {proc.returncode}): {err}")

        text = stdout.decode().strip()
        self._logger.info("OAuth subprocess response: %d chars", len(text))
        return _SubprocessResponse(text)

    async def _call_messages_api(self, **request_kwargs):
        import os
        if os.environ.get("CLAUDE_CODE_OAUTH_TOKEN"):
            return await self._call_messages_api_oauth(**request_kwargs)
        response = await self._get_client().messages.create(**request_kwargs)
        usage = getattr(response, "usage", None)
        input_tokens = int(getattr(usage, "input_tokens", 0) or 0)
        cache_creation_tokens = int(getattr(usage, "cache_creation_input_tokens", 0) or 0)
        cache_read_tokens = int(getattr(usage, "cache_read_input_tokens", 0) or 0)
        output_tokens = int(getattr(usage, "output_tokens", 0) or 0)
        prompt_tokens = input_tokens + cache_creation_tokens + cache_read_tokens
        total_tokens = prompt_tokens + output_tokens
        _record_token_usage(
            model=request_kwargs.get("model", self.model),
            prompt_tokens=prompt_tokens,
            completion_tokens=output_tokens,
            total_tokens=total_tokens,
        )
        return response

    async def _call_with_retry(self, **request_kwargs):
        last_exception = None

        for attempt in range(self.max_retries):
            try:
                return await asyncio.wait_for(
                    self._call_messages_api(**request_kwargs),
                    timeout=self.timeout,
                )
            except asyncio.TimeoutError:
                self._logger.error(
                    "LLM call timed out after %ss (attempt %d/%d)",
                    self.timeout,
                    attempt + 1,
                    self.max_retries,
                )
                last_exception = TimeoutError(f"LLM call timed out after {self.timeout}s")
                if attempt < self.max_retries - 1:
                    await asyncio.sleep(self.retry_delay)
                    continue
                raise last_exception
            except Exception as e:
                last_exception = e
                error_str = str(e).lower()
                is_rate_limit = any(
                    keyword in error_str
                    for keyword in ["rate limit", "rate_limit", "too many requests", "429"]
                )
                is_overloaded = any(
                    keyword in error_str
                    for keyword in [
                        "overloaded",
                        "500",
                        "502",
                        "503",
                        "504",
                        "internal server error",
                        "service unavailable",
                    ]
                )
                is_connection_error = any(
                    keyword in error_str
                    for keyword in [
                        "cannot connect",
                        "connection refused",
                        "connection reset",
                        "connectionerror",
                        "timeout",
                        "name resolution",
                        "temporary failure",
                        "network unreachable",
                    ]
                )

                if attempt < self.max_retries - 1 and (
                    is_rate_limit or is_overloaded or is_connection_error
                ):
                    if is_rate_limit:
                        backoff_delay = 60 + (attempt * 30)
                        error_type = "Rate limit"
                    elif is_connection_error:
                        backoff_delay = min(10 * (2 ** attempt), 60)
                        error_type = "Connection"
                    else:
                        backoff_delay = min(5 * (2 ** attempt), 60)
                        error_type = "Server overload"

                    self._logger.warning(
                        "%s error (attempt %d/%d), waiting %ss before retry...",
                        error_type,
                        attempt + 1,
                        self.max_retries,
                        backoff_delay,
                    )
                    await asyncio.sleep(backoff_delay)
                    continue

                if attempt >= self.max_retries - 1:
                    self._logger.error("Max retries (%d) reached, giving up", self.max_retries)
                raise

        raise last_exception

    def _build_request_kwargs(
        self,
        *,
        model: str,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
        tool_choice: Any = None,
        enable_thinking: bool = False,
        reasoning_effort: str = "medium",
        max_tokens: Optional[int] = None,
        **kwargs,
    ) -> Dict[str, Any]:
        api_messages, system = self._convert_messages_for_api(messages)
        normalized_model = self._normalize_model(model)
        resolved_max_tokens = (
            max_tokens
            or kwargs.pop("max_tokens", None)
            or self.llm_kwargs.get("max_tokens")
            or DEFAULT_MAX_TOKENS
        )

        request_kwargs: Dict[str, Any] = {
            "model": normalized_model,
            "messages": api_messages,
            "max_tokens": resolved_max_tokens,
        }
        if system:
            request_kwargs["system"] = system
        if tools:
            request_kwargs["tools"] = tools
            mapped_tool_choice = self._map_tool_choice(tool_choice)
            if mapped_tool_choice:
                request_kwargs["tool_choice"] = mapped_tool_choice

        temperature = kwargs.pop("temperature", self.llm_kwargs.get("temperature"))
        if temperature is not None:
            request_kwargs["temperature"] = temperature

        stop_sequences = kwargs.pop("stop_sequences", self.llm_kwargs.get("stop_sequences"))
        if stop_sequences:
            request_kwargs["stop_sequences"] = stop_sequences

        metadata = kwargs.pop("metadata", self.llm_kwargs.get("metadata"))
        if metadata:
            request_kwargs["metadata"] = metadata

        if enable_thinking:
            request_kwargs["thinking"] = {
                "type": "enabled",
                "budget_tokens": self._thinking_budget(reasoning_effort, resolved_max_tokens),
            }

        return request_kwargs

    @staticmethod
    def _map_tool_choice(tool_choice: Any) -> Optional[Dict[str, Any]]:
        if not tool_choice or tool_choice == "auto":
            return {"type": "auto"}
        if tool_choice in ("required", "any"):
            return {"type": "any"}
        if tool_choice == "none":
            return None
        if isinstance(tool_choice, dict):
            function = tool_choice.get("function", {})
            name = function.get("name")
            if name:
                return {"type": "tool", "name": name}
        if isinstance(tool_choice, str):
            return {"type": "tool", "name": tool_choice}
        return {"type": "auto"}

    @staticmethod
    def _parse_response_blocks(response) -> tuple[str, List[str], List[_ToolCall]]:
        content_blocks = getattr(response, "content", []) or []
        text_parts: List[str] = []
        reasoning_parts: List[str] = []
        tool_calls: List[_ToolCall] = []

        for block in content_blocks:
            block_type = getattr(block, "type", None)
            if block_type == "text":
                text_parts.append(getattr(block, "text", ""))
            elif block_type == "thinking":
                thinking_text = getattr(block, "thinking", None) or getattr(block, "text", "")
                if thinking_text:
                    reasoning_parts.append(thinking_text)
            elif block_type == "tool_use":
                tool_calls.append(
                    _ToolCall(
                        tool_call_id=getattr(block, "id", f"toolu_{uuid.uuid4().hex}"),
                        name=getattr(block, "name", ""),
                        arguments=getattr(block, "input", {}) or {},
                    )
                )

        return "\n".join(part for part in text_parts if part).strip(), reasoning_parts, tool_calls

    async def summarize_tool_result(
        self,
        *,
        content: str,
        tool_name: str,
        task: str = "",
        model: Optional[str] = None,
    ) -> Optional[str]:
        try:
            from gdpval_bench.token_tracker import reset_call_source, set_call_source

            source_token = set_call_source("summarizer")
        except ImportError:
            source_token = None

        try:
            logger.info(
                "Summarizing tool result from '%s': %s chars",
                tool_name,
                f"{len(content):,}",
            )
            max_input_chars = 200000
            if len(content) > max_input_chars:
                logger.warning(
                    "Pre-truncating content for summarization: %s -> %s chars",
                    f"{len(content):,}",
                    f"{max_input_chars:,}",
                )
                content = (
                    content[:max_input_chars]
                    + f"\n\n[TRUNCATED for summarization: original was {len(content):,} chars]"
                )

            task_hint = (
                f"\n\nUser's task: {task}\nSummarize with focus on information relevant to this task."
                if task
                else ""
            )
            prompt = f"""Tool '{tool_name}' returned a large result ({len(content):,} chars). Summarize it concisely.{task_hint}

**Guidelines:**
- Structured data (coordinates, steps, etc.): Keep key summary (totals, start/end), omit repetitive details.
- Markup content (HTML, XML): Extract text and key data only, ignore tags/scripts.
- Long documents: Keep structure outline and essential sections.
- Lists/arrays: Summarize count and most relevant items.
- Always preserve: numbers, URLs, file paths, IDs, key identifiers.

Content:
{content}

Concise summary:"""

            response = await self.complete(
                messages=[{"role": "user", "content": prompt}],
                tools=None,
                execute_tools=False,
                model=model or self.model,
                max_tokens=1024,
                enable_thinking=False,
            )
            summary = response["message"]["content"].strip()
            if not summary:
                return None
            result = f"[SUMMARY of {len(content):,} chars]\n{summary}"
            logger.info(
                "Tool result summarized: %s -> %s chars",
                f"{len(content):,}",
                f"{len(result):,}",
            )
            return result
        except Exception as e:
            logger.warning("Summarization failed for '%s': %s", tool_name, e)
            return None
        finally:
            if source_token is not None:
                reset_call_source(source_token)

    async def complete(
        self,
        messages: List[Dict[str, Any]] | str,
        tools: List[BaseTool] | None = None,
        execute_tools: bool = True,
        summary_prompt: Optional[str] = None,
        tool_result_callback: Optional[callable] = None,
        **kwargs,
    ) -> Dict[str, Any]:
        kwargs = dict(kwargs)
        if isinstance(messages, str):
            current_messages = [{"role": "user", "content": messages}]
            user_task = messages
        elif isinstance(messages, list):
            current_messages = copy.deepcopy(messages)
            user_task = next(
                (_extract_text(m.get("content", "")) for m in messages if m.get("role") == "user"),
                "",
            )
        else:
            raise ValueError("messages must be List[Dict] or str")

        request_model = kwargs.pop("model", self.model)
        enable_thinking = kwargs.pop("enable_thinking", self.enable_thinking)
        reasoning_effort = kwargs.pop("reasoning_effort", "medium")
        tool_choice = kwargs.pop("tool_choice", "auto")

        llm_tools = None
        tool_map: Dict[str, BaseTool] = {}
        if tools:
            llm_tools, tool_map = _prepare_tools_for_llmclient(tools)
            if llm_tools:
                enable_thinking = False
                self._logger.debug("Prepared %d tools for LLM", len(llm_tools))
            else:
                self._logger.warning("Tools provided but none could be prepared for LLM")

        await self._rate_limit()

        request_kwargs = self._build_request_kwargs(
            model=request_model,
            messages=current_messages,
            tools=list(llm_tools) if llm_tools else None,
            tool_choice=tool_choice,
            enable_thinking=enable_thinking,
            reasoning_effort=reasoning_effort,
            **kwargs,
        )
        response = await self._call_with_retry(**request_kwargs)

        assistant_text, reasoning_parts, tool_calls = self._parse_response_blocks(response)
        assistant_message: Dict[str, Any] = {
            "role": "assistant",
            "content": assistant_text,
        }
        if reasoning_parts:
            assistant_message["reasoning_content"] = reasoning_parts
        if tool_calls:
            assistant_message["tool_calls"] = [tool_call.as_dict() for tool_call in tool_calls]

        current_messages.append(assistant_message)

        tool_results = []
        if execute_tools and tool_calls and tools:
            self._logger.info("Executing %d tool calls...", len(tool_calls))

            for tool_call in tool_calls:
                tool_name = tool_call.function.name
                # Resolve tool instance: some providers return the short schema
                # name instead of the deduped LLM-visible tool key.
                tool_obj, ambiguous_tool_names = _resolve_tool_call_target(tool_name, tool_map)


                backend = None
                server_name = None
                if tool_obj:
                    try:
                        if getattr(tool_obj, "is_bound", False) and getattr(tool_obj, "runtime_info", None):
                            backend = tool_obj.runtime_info.backend.value
                            server_name = tool_obj.runtime_info.server_name
                        else:
                            backend_type = getattr(tool_obj, "backend_type", None)
                            backend_value = getattr(backend_type, "value", None) if backend_type else None
                            if backend_value and backend_value not in ("not_set",):
                                backend = backend_value
                    except Exception as e:
                        self._logger.warning(
                            "Failed to resolve backend for tool '%s': %s",
                            tool_name,
                            e,
                        )

                if backend is None and tool_name:
                    backend = _infer_backend_from_tool_name(tool_name)
                    if backend is None:
                        self._logger.warning(
                            "Could not resolve backend for tool '%s', recording will be skipped",
                            tool_name,
                        )

                try:
                    args = _safe_json_loads(tool_call.function.arguments, {})
                    args_str = json.dumps(args, ensure_ascii=False)[:200]
                    self._logger.info("Calling %s with args: %s", tool_name, args_str)
                except Exception:
                    pass

                if tool_obj is None:
                    if ambiguous_tool_names:
                        result = ToolResult(
                            status=ToolStatus.ERROR,
                            error=(
                                f"Tool '{tool_name}' is ambiguous; matches: "
                                f"{', '.join(ambiguous_tool_names)}"
                            )
                        )
                    else:
                        result = ToolResult(
                            status=ToolStatus.ERROR,
                            error=f"Tool '{tool_name}' not found",
                        )
                else:
                    try:
                        result = await _execute_tool_call(
                            tool=tool_obj,
                            openai_tool_call={
                                "id": tool_call.id,
                                "type": "function",
                                "function": {
                                    "name": tool_call.function.name,
                                    "arguments": tool_call.function.arguments,
                                },
                            },
                        )

                        if tool_result_callback and not result.is_error:
                            try:
                                result = await tool_result_callback(
                                    result=result,
                                    tool_name=tool_name,
                                    tool_call=tool_call,
                                    backend=backend,
                                )
                            except Exception as e:
                                self._logger.warning(
                                    "Tool result callback failed for %s: %s",
                                    tool_name,
                                    e,
                                )
                    except Exception as e:
                        result = ToolResult(status=ToolStatus.ERROR, error=str(e))

                tool_message = await _tool_result_to_message_async(
                    result,
                    tool_call_id=tool_call.id,
                    tool_name=tool_name,
                    task=user_task,
                    summarize_threshold=self.summarize_threshold_chars,
                    summarize_model=request_model,
                    enable_summarization=self.enable_tool_result_summarization,
                    llm_client=self,
                )
                current_messages.append(tool_message)
                tool_results.append(
                    {
                        "tool_call": tool_call,
                        "result": result,
                        "message": tool_message,
                        "backend": backend,
                        "server_name": server_name,
                    }
                )

            self._logger.info("Tool execution completed, %d tools executed", len(tool_results))

        iteration_summary = None
        if summary_prompt and tool_results:
            self._logger.debug("Requesting iteration summary from LLM")
            current_messages.append({"role": "system", "content": summary_prompt})
            await self._rate_limit()
            summary_request_kwargs = self._build_request_kwargs(
                model=request_model,
                messages=current_messages,
                enable_thinking=False,
            )
            summary_response = await self._call_with_retry(**summary_request_kwargs)
            summary_text, _, _ = self._parse_response_blocks(summary_response)
            iteration_summary = summary_text or ""
            current_messages.append({"role": "assistant", "content": iteration_summary})
            self._logger.debug(
                "Generated iteration summary: %s...",
                iteration_summary[:100],
            )

        return {
            "message": assistant_message,
            "tool_results": tool_results,
            "messages": current_messages,
            "has_tool_calls": bool(tool_calls),
            "iteration_summary": iteration_summary,
        }

    @staticmethod
    def format_messages_to_text(messages: List[Dict[str, Any]]) -> str:
        formatted = ""
        for msg in messages:
            role = msg.get("role", "unknown").upper()
            content = msg.get("content", "")
            formatted += f"[{role}]\n{_extract_text(content)}\n\n"
        return formatted
