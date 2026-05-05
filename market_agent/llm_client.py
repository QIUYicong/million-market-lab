"""
LLM 客户端 — 读取 config.json 或 Anthropic-兼容环境变量。
优先级：config.json > 环境变量 > 默认值
默认：LongCat-Flash-Thinking-2601 （https://api.longcat.chat/anthropic）
备份：MiniMax-M2.7-highspeed （http://bm.uf.yigechengzi.com/api）—— 见 start.bat
"""
import json
import os
from pathlib import Path
from typing import Dict

from langchain_anthropic import ChatAnthropic


def _load_config() -> Dict[str, str]:
    """从 config.json 加载配置，如果文件不存在或字段为空则返回空字典"""
    config_path = Path(__file__).parent.parent / "config.json"
    if not config_path.exists():
        return {}

    try:
        with open(config_path, "r", encoding="utf-8") as f:
            config = json.load(f)
            api_config = config.get("api", {})
            return {
                "api_key": api_config.get("api_key", "").strip(),
                "base_url": api_config.get("base_url", "").strip(),
                "model": api_config.get("model", "").strip(),
            }
    except Exception:
        return {}


_CONFIG = _load_config()

AUTH_TOKEN = (
    _CONFIG.get("api_key")
    or os.environ.get("ANTHROPIC_AUTH_TOKEN")
    or os.environ.get("MINIMAX_API_KEY")
    or ""
)
API_ENDPOINT = (
    _CONFIG.get("base_url")
    or os.environ.get("ANTHROPIC_BASE_URL")
    or os.environ.get("MINIMAX_API_ENDPOINT")
    or "https://api.longcat.chat/anthropic"
)
MODEL = (
    _CONFIG.get("model")
    or os.environ.get("ANTHROPIC_MODEL")
    or os.environ.get("ANTHROPIC_DEFAULT_SONNET_MODEL")
    or os.environ.get("ANTHROPIC_DEFAULT_OPUS_MODEL")
    or os.environ.get("ANTHROPIC_DEFAULT_HAIKU_MODEL")
    or os.environ.get("MINIMAX_MODEL")
    or "LongCat-Flash-Thinking-2601"
)


class AuthenticationError(RuntimeError):
    """Raised when LLM provider rejects authentication."""


def get_llm_runtime_config() -> Dict[str, str]:
    config_source = "config.json" if _CONFIG.get("api_key") else "environment variables"
    return {
        "auth_env": "ANTHROPIC_AUTH_TOKEN / MINIMAX_API_KEY",
        "base_url": API_ENDPOINT,
        "model": MODEL,
        "config_source": config_source,
    }


def get_llm(
    temperature: float = 0.7,
    max_tokens: int = 1500,
) -> ChatAnthropic:
    if not AUTH_TOKEN:
        raise RuntimeError("Missing ANTHROPIC_AUTH_TOKEN (or MINIMAX_API_KEY) in environment.")
    return ChatAnthropic(
        model=MODEL,
        anthropic_api_key=AUTH_TOKEN,
        anthropic_api_url=API_ENDPOINT,
        max_tokens=max_tokens,
        temperature=temperature,
        default_request_timeout=90,
        max_retries=2,  # 从 0 改为 2，增加重试机制
    )


def _longcat_messages_url(base_url: str) -> str:
    base = base_url.rstrip("/")
    if base.endswith("/v1/messages"):
        return base
    if base.endswith("/anthropic"):
        return base + "/v1/messages"
    if base.endswith("/v1"):
        return base + "/messages"
    if "/anthropic/" in base:
        return base + "/messages"
    return base + "/anthropic/v1/messages"


def _parse_text_content(content: object) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        texts: list[str] = []
        for block in content:
            if isinstance(block, dict):
                if block.get("type") == "text":
                    texts.append(str(block.get("text", "")))
            elif isinstance(block, str):
                texts.append(block)
        return "\n".join([t for t in texts if t])
    return str(content or "")


def invoke_llm_text(
    system: str,
    user: str,
    *,
    temperature: float = 0.7,
    max_tokens: int = 1500,
    timeout: float = 90.0,
) -> str:
    if not AUTH_TOKEN:
        raise RuntimeError("Missing ANTHROPIC_AUTH_TOKEN (or MINIMAX_API_KEY) in environment.")

    # LongCat 文档要求 Bearer 鉴权；Anthropic SDK 默认 x-api-key，故对 LongCat 走直连 HTTP。
    if "longcat.chat" in API_ENDPOINT:
        import requests

        url = _longcat_messages_url(API_ENDPOINT)
        payload = {
            "model": MODEL,
            "messages": [{"role": "user", "content": user}],
            "max_tokens": int(max_tokens),
            "temperature": float(temperature),
            "stream": False,
        }
        if system:
            payload["system"] = system
        response = requests.post(
            url,
            headers={
                "Authorization": f"Bearer {AUTH_TOKEN}",
                "Content-Type": "application/json",
            },
            json=payload,
            timeout=timeout,
        )
        if response.status_code in (401, 403):
            raise AuthenticationError(f"LongCat auth failed: HTTP {response.status_code} {response.text[:200]}")
        if response.status_code >= 400:
            raise RuntimeError(f"LongCat request failed: HTTP {response.status_code} {response.text[:200]}")
        data = response.json()
        return _parse_text_content(data.get("content"))

    # 非 LongCat 场景保留原 Anthropic SDK 路径
    from langchain_core.messages import HumanMessage, SystemMessage

    llm = get_llm(temperature=temperature, max_tokens=max_tokens)
    response = llm.invoke([SystemMessage(content=system), HumanMessage(content=user)])
    return _parse_text_content(getattr(response, "content", ""))
