from typing import List, Tuple

from src.errors import CallMeMaybeError
from src.core.llm_core import LLM
from src.core.models import FunctionDefinition
from src.core.decoders.base_decoder import DecoderBase
from src.core.decoders.free_decoder import FreeDecoder
from src.core.decoders.list_decoder import ListDecoder
from src.core.decoders.number_decoder import NumberDecoder
from src.core.vocab_processor import VocabProcessor
from src.settings import FREE_TEXT_PARAMETER_INSTRUCTIONS


class ConstrainedDecoder(DecoderBase):
    def __init__(self, llm: LLM) -> None:
        super().__init__(llm)
        self.vocab = VocabProcessor(llm)
        self.number_decoder = NumberDecoder(llm, self.vocab)
        self.list_decoder = ListDecoder(llm)
        self.free_decoder = FreeDecoder(llm, self.vocab)

    def generate_function_name(
        self,
        prompt_token_ids: List[int],
        functions: List[FunctionDefinition],
    ) -> str:
        return self.list_decoder.generate_function_name(
            prompt_token_ids, functions,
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
            if parameter_key[1] in FREE_TEXT_PARAMETER_INSTRUCTIONS:
                return self.free_decoder.generate_freely(prompt_token_ids)

            if parameter_key == ("fn_format_template", "template"):
                prefix, separator, template = user_input.partition(":")
                prefix = " ".join(prefix.lower().split())
                if separator and prefix in (
                    "template",
                    "format template",
                    "format the template",
                    "format the following template",
                ):
                    if template.startswith((" ", "\t")):
                        template = template[1:]
                    return self.list_decoder.generate_from_list(
                        prompt_token_ids,
                        [template],
                    )

            return self.list_decoder.generate_from_list(
                prompt_token_ids,
                self.list_decoder.get_content(user_input)
            )

        if parameter_type == "boolean":
            return self.list_decoder.generate_boolean(prompt_token_ids)

        raise CallMeMaybeError(f"Unsupported parameter type: {parameter_type}")
