from __future__ import annotations

import base64
import os
from dataclasses import dataclass, field
from pathlib import Path

from openai import AzureOpenAI, OpenAI


@dataclass
class ClientConfig:
    base_url: str
    model_name: str
    temperature: float = 0.0
    max_tokens: int = 30000
    top_p: float | None = None
    top_k: int | None = None
    api_key: str = "dummy"
    extra_body: dict = field(default_factory=dict)
    presence_penalty: float = 0.0
    frequency_penalty: float = 0.0
    backend: str = "openai"
    azure_endpoint: str = ""
    azure_api_version: str = "2024-12-01-preview"
    merge_system_into_user: bool = False
    assistant_prefill: str = ""


def build_messages(
    system_prompt: str,
    question_text: str,
    image_paths: list[Path],
    merge_system_into_user: bool = False,
    assistant_prefill: str = "",
) -> list[dict]:
    """Build OpenAI-compatible chat messages with optional images."""
    text = (system_prompt + "\n\n" + question_text) if merge_system_into_user else question_text
    user_content: list[dict] = [{"type": "text", "text": text}]

    for img_path in image_paths:
        suffix = img_path.suffix.lower()
        mime = "image/jpeg" if suffix in (".jpg", ".jpeg") else "image/png"
        b64 = base64.b64encode(img_path.read_bytes()).decode()
        user_content.append({
            "type": "image_url",
            "image_url": {"url": f"data:{mime};base64,{b64}"},
        })

    if merge_system_into_user:
        messages = [{"role": "user", "content": user_content}]
    else:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ]
    # Assistant prefill forces a reasoning mode for models whose chat
    # template branches on the assistant opener (e.g. phi4-rv <think>/<nothink>).
    if assistant_prefill:
        messages.append({"role": "assistant", "content": assistant_prefill})
    return messages


def _make_client(config: ClientConfig):
    """Create OpenAI or AzureOpenAI client based on backend."""
    if config.backend == "azure":
        api_key = config.api_key
        if api_key == "dummy":
            api_key = os.environ.get("AZURE_OPENAI_API_KEY", "")
        return AzureOpenAI(
            azure_endpoint=config.azure_endpoint,
            api_key=api_key,
            api_version=config.azure_api_version,
            timeout=10800,
        )
    return OpenAI(base_url=config.base_url, api_key=config.api_key, timeout=10800)


def query(
    config: ClientConfig,
    system_prompt: str,
    question_text: str,
    image_paths: list[Path],
) -> str:
    """Send a question to the model and return the response text."""
    client = _make_client(config)
    messages = build_messages(system_prompt, question_text, image_paths, merge_system_into_user=config.merge_system_into_user, assistant_prefill=config.assistant_prefill)

    kwargs = {}
    if config.extra_body:
        kwargs["extra_body"] = config.extra_body

    if config.backend == "azure":
        kwargs["max_completion_tokens"] = config.max_tokens
    else:
        kwargs["max_tokens"] = config.max_tokens

    if config.top_p is not None:
        kwargs["top_p"] = config.top_p
    if config.top_k is not None:
        # OpenAI SDK doesn't support top_k natively. Pass via extra_body for vLLM/SGLang
        eb = kwargs.setdefault("extra_body", {})
        eb["top_k"] = config.top_k
    if config.assistant_prefill:
        # Continue the prefilled assistant turn instead of starting a new one,
        # so the <think>/<nothink> opener is honored by vLLM.
        eb = kwargs.setdefault("extra_body", {})
        eb["continue_final_message"] = True
        eb["add_generation_prompt"] = False

    response = client.chat.completions.create(
        model=config.model_name,
        messages=messages,
        temperature=config.temperature,
        presence_penalty=config.presence_penalty,
        frequency_penalty=config.frequency_penalty,
        **kwargs,
    )
    msg = response.choices[0].message
    # vLLM (0.18+) emits the field as `reasoning`; SGLang emits it as
    # `reasoning_content`. Check both so Gemma4/Qwen3 traces aren't lost.
    rc = getattr(msg, "reasoning", None) or getattr(msg, "reasoning_content", None)
    content = msg.content or ""
    if config.assistant_prefill:
        # The prefilled opener is not echoed back; prepend it so the saved
        # output keeps the canonical <think>...</think>{ans} / <nothink>{ans} shape.
        return config.assistant_prefill + content
    if rc:
        return f"<think>\n{rc}\n</think>\n{content}"
    return content
