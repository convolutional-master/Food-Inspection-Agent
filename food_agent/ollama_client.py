"""A thin client for the local Ollama server: chat with images and tool calls."""
from __future__ import annotations

import base64
import io
import json
from dataclasses import dataclass, field

import requests
from PIL import Image

from . import config


def image_to_b64(image: Image.Image, max_side: int | None = None, quality: int = 90) -> str:
    """JPEG-encode an image for Ollama, shrinking it first if it is larger than ``max_side``."""
    image = image.convert("RGB")
    if max_side and max(image.size) > max_side:
        scale = max_side / max(image.size)
        image = image.resize((max(1, round(image.width * scale)), max(1, round(image.height * scale))),
                             Image.LANCZOS)
    buf = io.BytesIO()
    image.save(buf, format="JPEG", quality=quality)
    return base64.b64encode(buf.getvalue()).decode()


@dataclass
class ToolCall:
    name: str
    arguments: dict


@dataclass
class Reply:
    content: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    raw_message: dict = field(default_factory=dict)
    prompt_tokens: int = 0
    output_tokens: int = 0
    seconds: float = 0.0


class OllamaClient:
    def __init__(self, model: str | None = None, host: str | None = None,
                 num_ctx: int | None = None, keep_alive: str = "30m", timeout: int = 600):
        self.model = model or config.QWEN_TAG
        self.host = (host or config.OLLAMA_HOST).rstrip("/")
        self.num_ctx = num_ctx or config.QWEN_NUM_CTX
        self.keep_alive = keep_alive
        self.timeout = timeout

    def chat(self, messages: list[dict], tools: list[dict] | None = None,
             temperature: float = 0.0, num_predict: int = 512, fmt: dict | str | None = None) -> Reply:
        """One chat turn. ``messages`` use Ollama's format; images go in a message's ``images`` list."""
        body = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "keep_alive": self.keep_alive,
            "options": {"temperature": temperature, "num_ctx": self.num_ctx,
                        "num_predict": num_predict, "seed": 0},
        }
        if tools:
            body["tools"] = tools
        if fmt:
            body["format"] = fmt
        resp = requests.post(f"{self.host}/api/chat", json=body, timeout=self.timeout)
        if resp.status_code != 200:
            raise RuntimeError(f"Ollama returned {resp.status_code}: {resp.text[:500]}")
        data = resp.json()
        msg = data.get("message", {})
        calls = []
        for call in msg.get("tool_calls") or []:
            fn = call.get("function", {})
            args = fn.get("arguments") or {}
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    args = {"_raw": args}
            calls.append(ToolCall(fn.get("name", ""), args))
        return Reply(
            content=(msg.get("content") or "").strip(),
            tool_calls=calls,
            raw_message=msg,
            prompt_tokens=data.get("prompt_eval_count", 0) or 0,
            output_tokens=data.get("eval_count", 0) or 0,
            seconds=(data.get("total_duration", 0) or 0) / 1e9,
        )

    def unload(self) -> None:
        """Ask Ollama to free the model's GPU memory now."""
        requests.post(f"{self.host}/api/generate",
                      json={"model": self.model, "keep_alive": 0}, timeout=120)

    def loaded_models(self) -> list[dict]:
        resp = requests.get(f"{self.host}/api/ps", timeout=30)
        resp.raise_for_status()
        return resp.json().get("models", [])


def tool_spec(name: str, description: str, properties: dict | None = None,
              required: list[str] | None = None) -> dict:
    """Build one entry of Ollama's ``tools`` list."""
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": properties or {}, "required": required or []},
    }}
