from typing import Protocol, runtime_checkable


@runtime_checkable
class LLMProvider(Protocol):
    model: str

    def generate(self, prompt: str, max_output_tokens: int = 100) -> str:
        ...
