"""Quantized Gemma inference wrapper with deterministic sampling and token budgeting (FR-06, NFR-02)."""

import json
import os
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Dict, List, Optional


@dataclass
class GemmaConfig:
    """Configuration for local (Ollama) or hosted (Google GenAI) Gemma execution."""

    model_name: str = "gemma4:31b"
    temperature: float = 0.2  # Must remain <= 0.3 for deterministic normative phrasing
    max_context_tokens: int = 16384
    context_budget_ratio: float = 0.70
    max_retries: int = 3
    timeout_sec: int = 120
    backend: str = "ollama"  # Supported: "ollama", "genai"
    api_key: Optional[str] = None
    ollama_url: str = ""


class GemmaClient:
    """Manages Gemma model calls, JSON schema enforcement, retries, and context safety."""

    def __init__(self, config: Optional[GemmaConfig] = None) -> None:
        """Validates deterministic temperature constraint and stores runtime configuration."""
        self.config = config or GemmaConfig()

        if not self.config.ollama_url:
            host = os.environ.get("OLLAMA_HOST", "http://163.143.132.112:11434").rstrip("/")
            if not host.startswith("http"):
                host = f"http://{host}"
            if not host.endswith("/api/chat"):
                host = f"{host}/api/chat"
            self.config.ollama_url = host
    
        if self.config.temperature > 0.3:
            raise ValueError(
                f"FR-06 requires temperature <= 0.3 for deterministic ISO generation "
                f"(got {self.config.temperature})."
            )
        if not (0.1 <= self.config.context_budget_ratio <= 1.0):
            raise ValueError("context_budget_ratio must be between 0.1 and 1.0.")

        self._genai_client: Any = None

    def estimate_tokens(self, text: str) -> int:
        """Estimates prompt token length (~4 characters per token)."""
        return max(1, len(text) // 4)

    @property
    def max_prompt_tokens(self) -> int:
        """Returns the maximum safe token payload allowed under the 70% context cap."""
        return int(self.config.max_context_tokens * self.config.context_budget_ratio)

    def check_token_budget(self, prompt: str) -> bool:
        """Returns True if prompt fits within 70% of max_context_tokens (NFR-02)."""
        return self.estimate_tokens(prompt) <= self.max_prompt_tokens

    def sub_chunk_text(self, text: str, max_tokens: Optional[int] = None) -> List[str]:
        """Splits oversized section text at paragraph boundaries ('\\n\\n') when over budget."""
        limit = max_tokens or self.max_prompt_tokens
        cleaned = text.strip()
        if not cleaned:
            return []
        if self.estimate_tokens(cleaned) <= limit:
            return [cleaned]

        paragraphs = [p.strip() for p in cleaned.split("\n\n") if p.strip()]
        chunks: List[str] = []
        current_parts: List[str] = []
        current_tokens = 0

        for para in paragraphs:
            para_tokens = self.estimate_tokens(para)
            # If a single paragraph exceeds limit, split by character window
            if para_tokens > limit:
                if current_parts:
                    chunks.append("\n\n".join(current_parts))
                    current_parts = []
                    current_tokens = 0
                char_step = max(200, limit * 4)
                for idx in range(0, len(para), char_step):
                    chunks.append(para[idx : idx + char_step].strip())
                continue

            if current_tokens + para_tokens > limit and current_parts:
                chunks.append("\n\n".join(current_parts))
                current_parts = [para]
                current_tokens = para_tokens
            else:
                current_parts.append(para)
                current_tokens += para_tokens

        if current_parts:
            chunks.append("\n\n".join(current_parts))

        return chunks

    @staticmethod
    def _extract_json_payload(raw_response: str) -> Dict[str, Any]:
        """Strips Markdown code fences and parses a JSON dictionary from model output."""
        text = raw_response.strip()
        # Strip ```json ... ``` or ``` ... ``` wrappers
        fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
        if fence_match:
            text = fence_match.group(1).strip()
        else:
            start = text.find("{")
            end = text.rfind("}")
            if start != -1 and end != -1 and end > start:
                text = text[start : end + 1]

        parsed = json.loads(text)
        if not isinstance(parsed, dict):
            raise ValueError(f"Expected JSON object (dict), got {type(parsed).__name__}.")
        return parsed

    def _call_genai(self, prompt: str, system_instruction: str) -> str:
        """Executes inference against Google GenAI SDK."""
        from google import genai
        from google.genai import types

        if self._genai_client is None:
            api_key = self.config.api_key or os.environ.get("GEMINI_API_KEY")
            if not api_key:
                raise RuntimeError("GEMINI_API_KEY is not set for backend='genai'.")
            self._genai_client = genai.Client(api_key=api_key)

        gen_config = types.GenerateContentConfig(
            temperature=self.config.temperature,
            response_mime_type="application/json",
            system_instruction=system_instruction or None,
        )
        response = self._genai_client.models.generate_content(
            model=self.config.model_name,
            contents=prompt,
            config=gen_config,
        )
        return response.text or ""

    def _call_ollama(self, prompt: str, system_instruction: str) -> str:
        """Executes local quantized Gemma inference via Ollama's REST API."""
        messages: List[Dict[str, str]] = []
        if system_instruction:
            messages.append({"role": "system", "content": system_instruction})
        messages.append({"role": "user", "content": prompt})

        payload = {
            "model": self.config.model_name,
            "messages": messages,
            "format": "json",
            "stream": False,
            "options": {
                "temperature": self.config.temperature,
                "num_ctx": self.config.max_context_tokens,
            },
        }
        req = urllib.request.Request(
            self.config.ollama_url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.config.timeout_sec) as resp:
                body = json.loads(resp.read().decode("utf-8"))
                return body.get("message", {}).get("content", "")
        except urllib.error.URLError as exc:
            raise RuntimeError(f"Local Ollama connection failed: {exc}") from exc

    def generate_json(self, prompt: str, system_instruction: str = "") -> Dict[str, Any]:
        """Sends prompt to Gemma with retry/backoff logic and parses validated JSON output."""
        last_error: Optional[Exception] = None

        for attempt in range(1, self.config.max_retries + 1):
            try:
                if self.config.backend == "ollama":
                    raw_text = self._call_ollama(prompt, system_instruction)
                elif self.config.backend == "genai":
                    raw_text = self._call_genai(prompt, system_instruction)
                else:
                    raise ValueError(f"Unsupported Gemma backend: {self.config.backend}")

                return self._extract_json_payload(raw_text)
            except Exception as exc:
                last_error = exc
                if attempt < self.config.max_retries:
                    time.sleep(min(2 ** (attempt - 1), 4))

        raise RuntimeError(
            f"Gemma JSON generation failed after {self.config.max_retries} attempts: {last_error}"
        )