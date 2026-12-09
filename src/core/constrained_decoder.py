from typing import List, Tuple

from src.errors import CallMeMaybeError
from src.core.llm_core import LLM
from src.core.models import FunctionDefinition
from src.core.decoders.base_decoder import DecoderBase
from src.core.decoders.number_decoder import NumberDecoder
from src.core.decoders.list_decoder import ListDecoder
from src.core.vocab_processor import VocabProcessor


class ConstrainedDecoder(DecoderBase):
    def __init__(self, llm: LLM) -> None:
        super().__init__(llm)
        self.vocab = VocabProcessor(llm)
        self.number_decoder = NumberDecoder(llm, self.vocab)
        self.list_decoder = ListDecoder(llm)

    def generate_function_name(
        self,
        prompt_token_ids: List[int],
        functions: List[FunctionDefinition],
    ) -> str:
        return self.list_decoder.generate_function_name(
            prompt_token_ids, functions,
        )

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
                return self.llm.decode(generated_tokens).removesuffix("|")

        raise CallMeMaybeError(
            "LLM did not finish text generation before the token limit."
        )

    def generate_parameter_value(
        self,
        user_input: str,
        prompt_token_ids: List[int],
        parameter_type: str,
        parameter_key: Tuple[str, str]
    ) -> float | int | str | bool:
        if parameter_type == "number":
            return self.number_decoder.generate_number(
                prompt_token_ids
            )

        if parameter_type == "integer":
            return self.number_decoder.generate_integer(prompt_token_ids)

        if parameter_type == "string":
            if parameter_key[1] == "regex":
                return self.generate_freely(prompt_token_ids)

            return self.list_decoder.generate_from_list(
                prompt_token_ids,
                self.list_decoder.get_content(user_input)
            )

        if parameter_type == "boolean":
            return self.list_decoder.generate_boolean(prompt_token_ids)

        raise CallMeMaybeError(f"Unsupported parameter type: {parameter_type}")
