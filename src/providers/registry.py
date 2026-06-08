from typing import Callable

from .base import LLMProvider
from .codex_oauth import CodexOAuthProvider

ProviderFactory = Callable[[str], LLMProvider]

_REGISTRY: dict[str, ProviderFactory] = {
    "codex": lambda model: CodexOAuthProvider(model),
}


def register_provider(name: str, factory: ProviderFactory) -> None:
    """Register a new provider backend (e.g. 'vertexai', 'anthropic', 'ollama')."""
    _REGISTRY[name] = factory


def get_provider(backend: str, model: str) -> LLMProvider:
    if backend not in _REGISTRY:
        raise ValueError(
            f"Unknown provider backend '{backend}'. "
            f"Registered: {sorted(_REGISTRY)}"
        )
    return _REGISTRY[backend](model)


def _lazy_register_openai_api() -> None:
    try:
        from .openai_api import OpenAIAPIProvider
    except ImportError:
        return
    _REGISTRY["openai"] = lambda model: OpenAIAPIProvider(model)


def _lazy_register_anthropic_api() -> None:
    try:
        from .anthropic_api import AnthropicAPIProvider
    except ImportError:
        return
    _REGISTRY["anthropic"] = lambda model: AnthropicAPIProvider(model)


_lazy_register_openai_api()
_lazy_register_anthropic_api()
