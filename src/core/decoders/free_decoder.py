"""Greedy generation of free-text parameters."""

from typing import List

from src.core.decoders.base_decoder import DecoderBase
from src.core.llm_core import LLM
from src.core.vocab_processor import VocabProcessor
from src.errors import CallMeMaybeError


class FreeDecoder(DecoderBase):
    """Generate text until a token containing the closing pipe is selected."""

    def __init__(self, llm: LLM, vocab: VocabProcessor) -> None:
        super().__init__(llm)
        self.vocab = vocab

    def generate_freely(
        self,
        prompt_token_ids: List[int],
        max_tokens: int = 64,
    ) -> str:
        generated_tokens: List[int] = []

        for _ in range(max_tokens):
            input_ids = prompt_token_ids + generated_tokens
            logits = self.llm.get_logits(input_ids)

            next_token = max(
                range(len(logits)),
                key=lambda token_id: logits[token_id],
            )
            generated_tokens.append(next_token)

            if next_token in self.vocab.pipe_end_token_ids:
                text = self.llm.decode(generated_tokens)
                if text is None:
                    raise CallMeMaybeError("LLM did not decode generated text.")
                value, delimiter, _ = text.partition("|")
                if delimiter:
                    return value

        raise CallMeMaybeError(
            "LLM did not finish text generation before the token limit."
        )
