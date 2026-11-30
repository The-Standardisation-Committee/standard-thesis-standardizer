"""Local Ollama inference. No Python package dependencies."""
import json
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


class GemmaClient:
    def __init__(self, model="gemma3:4b", context=8192):
        self.model = model
        self.max_context_tokens = context

    def fits(self, prompt):
        # Conservative byte bound, including a margin for the chat template.
        return len(prompt.encode("utf-8")) + 128 <= int(self.max_context_tokens * 0.70)

    def generate_json(self, prompt):
        if not self.fits(prompt):
            raise ValueError("Prompt exceeds the configured context budget")
        options = dict(temperature=0, seed=42, num_ctx=self.max_context_tokens,
                       num_predict=int(self.max_context_tokens * 0.30))
        payload = dict(model=self.model, prompt=prompt, format="json",
                       stream=False, options=options)
        request = Request("http://localhost:11434/api/generate",
                          data=json.dumps(payload).encode(),
                          headers={"Content-Type": "application/json"})
        for attempt in range(3):
            try:
                with urlopen(request, timeout=180) as response:
                    result = json.load(response)
                if result.get("done_reason") == "length":
                    raise ValueError("Gemma output exceeded the response budget")
                return json.loads(result["response"])
            except (HTTPError, URLError, TimeoutError) as exc:
                if isinstance(exc, HTTPError) and exc.code < 500 and exc.code != 429:
                    raise RuntimeError(f"Ollama HTTP {exc.code}. Check model installation.") from exc
                if attempt == 2:
                    raise RuntimeError("Local Ollama did not respond successfully") from exc
                time.sleep(2 ** attempt)
