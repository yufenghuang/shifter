"""Model text processing independent of recipe execution and scheduling."""

from __future__ import annotations

from typing import Any, Mapping, Protocol, runtime_checkable


@runtime_checkable
class ModelProcessor(Protocol):
    def encode(
        self,
        prompt: str,
        *,
        messages: Any | None = None,
        options: Mapping[str, Any] | None = None,
    ) -> list[int]: ...

    def decode(self, tokens: Any) -> str: ...
    def is_eos(self, token: int) -> bool: ...


class PreparedModelProcessor:
    """Immutable processing view exposed by a prepared backend.

    Backend libraries may own the tokenizer object, but request processing uses
    it through this processing-layer interface rather than through a logical
    execution mode.
    """

    def __init__(self, backend, chat_template=None):
        self._backend = backend
        self._chat_template = chat_template

    def with_chat_template(self, source):
        from .templates import ChatTemplate
        backend = self._backend
        template = ChatTemplate(source, getattr(backend, "tokenizer_config", {}))
        return PreparedModelProcessor(backend, template)

    def encode(self, prompt, *, messages=None, options=None):
        backend = self._backend
        if messages is not None:
            direct_chat = getattr(backend, "encode_chat", None)
            if self._chat_template is None and callable(direct_chat):
                tokens = direct_chat(messages, options or {})
            else:
                formatter = (self._chat_template.render if self._chat_template is not None
                             else getattr(backend, "format_chat", None))
                if not callable(formatter):
                    raise NotImplementedError("selected recipe does not support chat templates")
                prompt = formatter(messages, options or {})
                tokenizer = getattr(backend, "tokenize_chat", None)
                if callable(tokenizer):
                    tokens = tokenizer(prompt)
                else:
                    tokens = backend.tokenize(prompt)
        else:
            tokens = backend.tokenize(prompt)
        result = list(tokens)
        if any(isinstance(token, bool) or not isinstance(token, int) for token in result):
            raise RuntimeError("tokenizer returned invalid token IDs")
        return result

    def decode(self, tokens):
        return str(self._backend.detokenize(tokens))

    def is_eos(self, token):
        check = getattr(self._backend, "is_eos", None)
        return bool(check(token)) if callable(check) else False


__all__ = ["ModelProcessor", "PreparedModelProcessor"]
