import json
import logging
import time
from pathlib import Path

import httpx

log = logging.getLogger(__name__)

CODEX_AUTH_PATH = Path.home() / ".codex" / "auth.json"
CHATGPT_BACKEND_URL = "https://chatgpt.com/backend-api/codex/responses"


def _load_codex_auth() -> dict:
    if not CODEX_AUTH_PATH.exists():
        raise RuntimeError(
            f"Codex auth not found at {CODEX_AUTH_PATH}. Run 'codex login' first."
        )
    with open(CODEX_AUTH_PATH) as f:
        data = json.load(f)
    tokens = data.get("tokens", {})
    access_token = tokens.get("access_token")
    account_id = tokens.get("account_id")
    if not access_token or not account_id:
        raise RuntimeError("Codex auth.json is missing access_token or account_id.")
    return {"access_token": access_token, "account_id": account_id}


class CodexOAuthProvider:
    """Calls OpenAI models through the ChatGPT Codex backend using OAuth tokens.

    Works with any model id the Codex backend accepts (e.g. gpt-5.3, gpt-5, gpt-5-codex).
    """

    def __init__(
        self,
        model: str,
        timeout: float = 180.0,
        max_retries: int = 5,
        retry_backoff: float = 2.0,
    ):
        self.model = model
        self.timeout = timeout
        self.max_retries = max_retries
        self.retry_backoff = retry_backoff
        self._auth = _load_codex_auth()

    def generate(self, prompt: str, max_output_tokens: int = 100) -> str:
        last_exc: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                return self._generate_once(prompt, max_output_tokens)
            except httpx.HTTPStatusError as e:
                status = e.response.status_code
                if status < 500 and status != 429:
                    raise
                last_exc = e
            except (httpx.TransportError, httpx.ReadTimeout) as e:
                last_exc = e
            if attempt < self.max_retries:
                sleep = self.retry_backoff ** attempt
                log.warning("Transient error (%s); retry %d/%d in %.1fs",
                            type(last_exc).__name__, attempt + 1, self.max_retries, sleep)
                time.sleep(sleep)
        raise last_exc  # type: ignore[misc]

    def _generate_once(self, prompt: str, max_output_tokens: int) -> str:
        with httpx.Client(timeout=self.timeout) as client:
            collected: list[str] = []
            with client.stream(
                "POST",
                CHATGPT_BACKEND_URL,
                headers={
                    "Authorization": f"Bearer {self._auth['access_token']}",
                    "Content-Type": "application/json",
                    "Accept": "text/event-stream",
                    "chatgpt-account-id": self._auth["account_id"],
                },
                json={
                    "model": self.model,
                    "instructions": "",
                    "input": [{"role": "user", "content": prompt}],
                    "stream": True,
                    "store": False,
                },
            ) as resp:
                resp.raise_for_status()
                for line in resp.iter_lines():
                    if not line or not line.startswith("data: "):
                        continue
                    data = line[6:]
                    if data == "[DONE]":
                        break
                    try:
                        parsed = json.loads(data)
                    except json.JSONDecodeError:
                        continue
                    if parsed.get("type") == "response.output_text.delta":
                        collected.append(parsed.get("delta", ""))
            return "".join(collected).strip()
