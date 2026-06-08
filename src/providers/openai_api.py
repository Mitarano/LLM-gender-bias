import os

from openai import OpenAI


class OpenAIAPIProvider:
    """Calls OpenAI models through the public API using an API key.

    Provided as an alternative to CodexOAuthProvider so the same pipeline can
    run against API-key deployments or non-Codex accounts.
    """

    def __init__(self, model: str, api_key: str | None = None):
        self.model = model
        self._client = OpenAI(api_key=api_key or os.environ.get("OPENAI_API_KEY"))

    def generate(self, prompt: str, max_output_tokens: int = 100) -> str:
        response = self._client.responses.create(
            model=self.model,
            input=prompt,
            max_output_tokens=max_output_tokens,
        )
        return (response.output_text or "").strip()
