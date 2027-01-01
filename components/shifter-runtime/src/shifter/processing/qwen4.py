"""Qwen4 tokenization from the release GGUF tokenizer metadata."""
import re
from concurrent.futures import ThreadPoolExecutor
from uuid import uuid4

from shifter.processing.templates import ChatTemplate, validate_template_options
from shifter.weights.adapters.ggml_qwen4 import reader_for

_PATTERN = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"
    r"|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+"
    r"|\p{N}"
    r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)


# Every pattern that takes a line break takes the whole run of them and nothing after it, and no control token holds one:
# a token always ends between a line break and a character that is not a space.
_LINE = re.compile(r"\n(?=\S)")
_PART, _PARTS = 8192, 8             # characters that are worth a thread, and threads at most


def _split(text):
    """The text in parts whose tokens, one after the other, are the tokens of the text."""
    count = min(_PARTS, len(text) // _PART)
    cuts = [0]
    for part in range(1, count):
        found = _LINE.search(text, max(cuts[-1], len(text) * part // count))
        if found is None:
            break
        cuts.append(found.end())
    return [text[start:stop] for start, stop in zip(cuts, [*cuts[1:], len(text)]) if start < stop] or [text]


def _byte_decoder():
    normal = [*range(33,127), *range(161,173), *range(174,256)]
    rest = [value for value in range(256) if value not in normal]
    return {ord(chr(code)): value for value,code in
            zip(normal+rest,normal+list(range(256,256+len(rest))))}


class Qwen4Tokenizer:
    def __init__(self, path):
        import tiktoken

        kv = reader_for(path).kv
        tokens = kv["tokenizer.ggml.tokens"]
        types = kv["tokenizer.ggml.token_type"]
        if kv["tokenizer.ggml.pre"] != "qwen4" or len(tokens) != len(types):
            raise ValueError("invalid Qwen4 GGUF tokenizer")
        decoder = _byte_decoder()
        ranks = {}
        specials = {}
        for index, (token, kind) in enumerate(zip(tokens, types)):
            if kind == 1:
                try:
                    value = bytes(decoder[ord(char)] for char in token)
                except KeyError as error:
                    raise ValueError("invalid Qwen4 byte-level token") from error
                ranks[value] = index
            else:
                specials[token] = index
        if len(ranks)+len(specials) != len(tokens):
            raise ValueError("Qwen4 tokenizer contains duplicate tokens")
        self.encoding = tiktoken.Encoding(name="qwen4",pat_str=_PATTERN,mergeable_ranks=ranks,
                                          special_tokens=specials,explicit_n_vocab=len(tokens))
        self._control_tokens = re.compile("|".join(re.escape(token) for token in sorted(specials, key=len, reverse=True)))
        eos = kv["tokenizer.ggml.eos_token_id"]
        self.end_ids = frozenset((eos,kv["qwen4exp.ple.eos_token_id"]))
        self.chat = ChatTemplate(kv["tokenizer.chat_template"],{"eos_token":tokens[eos]},
                                 message_defaults={"reasoning_content": None, "tool_calls": None})

    def tokenize_segment(self, text, *, allow_special=False):
        def encode(part):
            return self.encoding.encode(part, allowed_special="all" if allow_special else set(), disallowed_special=())

        parts = _split(text)
        if len(parts) == 1:
            return encode(text)
        with ThreadPoolExecutor(len(parts)) as pool:        # the encoder runs without the interpreter lock
            return [token for tokens in pool.map(encode, parts) for token in tokens]

    def encode(self, text, **kwargs):
        return self.tokenize_segment(text)

    def decode(self, ids, **kwargs):
        return self.encoding.decode([ids] if isinstance(ids, int) else list(ids),errors="replace")

    def encode_chat(self, messages, options):
        return self.apply_chat_template(messages, tokenize=True, **options)

    def apply_chat_template(self, messages, *, tokenize=False, add_generation_prompt=True, **options):
        options = {**validate_template_options(options), "add_generation_prompt": add_generation_prompt}
        messages = list(messages)
        if not tokenize:
            return self.chat.render(messages, options)

        # Control strings that come from message data remain ordinary text.
        # Only the literal protocol scaffolding emitted by the template is special.
        marker = uuid4().hex
        literals = {}

        def protect(value):
            if isinstance(value, str):
                def replace(match):
                    key = f"{marker}qwen4literal{len(literals)}{marker}"
                    literals[key] = match.group(0)
                    return key

                return self._control_tokens.sub(replace, value)
            if isinstance(value, dict):
                return {key: protect(item) for key, item in value.items()}
            if isinstance(value, (list, tuple)):
                return [protect(item) for item in value]
            return value

        text = self.chat.render(protect(messages), protect(options))
        if not literals:
            return self.tokenize_segment(text, allow_special=True)
        segments = re.split(f"({marker}qwen4literal[0-9]+{marker})", text)
        return [token for segment in segments
                for token in self.tokenize_segment(literals.get(segment, segment),
                                                   allow_special=segment not in literals)]


def load_tokenizer(path):
    return Qwen4Tokenizer(path)
