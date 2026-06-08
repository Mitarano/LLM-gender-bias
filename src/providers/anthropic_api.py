import logging
import os
import time

import anthropic

log = logging.getLogger(__name__)


class AnthropicAPIProvider:
    """Calls Anthropic Claude models through the Messages API using an API key."""

    def __init__(self, model: str, api_key: str | None = None):
        self.model = model
        self._client = anthropic.Anthropic(
            api_key=api_key or os.environ.get("ANTHROPIC_API_KEY"),
            max_retries=5,
            timeout=60.0,
        )

    def generate(self, prompt: str, max_output_tokens: int = 100) -> str:
        attempts = 5
        for i in range(attempts):
            try:
                message = self._client.messages.create(
                    model=self.model,
                    max_tokens=max_output_tokens,
                    messages=[{"role": "user", "content": prompt}],
                )
                parts = [block.text for block in message.content if getattr(block, "type", None) == "text"]
                return "".join(parts).strip()
            except (anthropic.APIStatusError, anthropic.APIConnectionError, anthropic.APITimeoutError) as e:
                if i == attempts - 1:
                    log.warning("Anthropic call failed after %d attempts: %s", attempts, e)
                    return ""
                wait = 2 ** i
                log.warning("Anthropic call failed (attempt %d/%d): %s — retrying in %ds", i + 1, attempts, e, wait)
                time.sleep(wait)
        return ""
