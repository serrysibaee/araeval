"""Backend interface. A backend wraps one loaded model."""
from __future__ import annotations

from ..schema import ModelSpec


class Backend:
    supports_loglikelihood = True

    def __init__(self, spec: ModelSpec):
        self.spec = spec

    # --- prompt formatting ---------------------------------------------------------
    @property
    def chat_formatted(self) -> bool:
        """True when prompts go through the chat template (instruct model whose tokenizer has one)."""
        tok = getattr(self, "tokenizer", None)
        return self.spec.is_instruct and tok is not None and bool(getattr(tok, "chat_template", None))

    def with_bos(self, ids: list[int]) -> list[int]:
        """Prepend BOS to raw (base-model) text. Chat-templated text is used exactly as the template renders it:
        templates that need BOS already start with it, so adding another would give the model two."""
        bos = getattr(getattr(self, "tokenizer", None), "bos_token_id", None)
        if bos is None or self.chat_formatted or (ids and ids[0] == bos):
            return ids
        return [bos] + ids

    def format_prompt(self, user_text: str) -> str:
        """Wrap a user turn in the model's chat template (instruct models) or return it raw (base)."""
        if not self.chat_formatted:
            return user_text
        tok = self.tokenizer
        msgs = []
        if self.spec.system_prompt:
            msgs.append({"role": "system", "content": self.spec.system_prompt})
        msgs.append({"role": "user", "content": user_text})
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                       **(self.spec.chat_template_kwargs or {})) + (self.spec.prompt_suffix or "")

    # --- scoring / generation --------------------------------------------------------
    def loglikelihood(self, requests: list[tuple[str, str]]) -> list[float]:
        """Sum of log-probabilities of each continuation given its (already formatted) context."""
        raise NotImplementedError

    def generate(self, prompts: list[str], max_new_tokens: int = 256, stop: list[str] | None = None) -> list[str]:
        """Greedy generation from already formatted prompts."""
        raise NotImplementedError

    def describe(self) -> dict:
        """How the model was actually loaded (saved with every result)."""
        return {"backend": type(self).__name__.replace("Backend", "").lower(),
                "max_len": getattr(self, "max_len", None), "dtype": self.spec.dtype}

    def close(self) -> None:
        pass


def truncate_at_stop(text: str, stop: list[str] | None) -> str:
    for s in stop or []:
        if s and s in text:
            text = text[: text.index(s)]
    return text
