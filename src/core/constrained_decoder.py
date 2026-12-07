from typing import List, Set, Tuple

from src.errors import CallMeMaybeError
from src.core.llm_core import LLM
from src.core.models import FunctionDefinition
from src.core.decoders.base_decoder import DecoderBase
from src.core.decoders.number_decoder import NumberDecoder
from src.core.vocab_processor import VocabProcessor


class ConstrainedDecoder(DecoderBase):
    def __init__(self, llm: LLM) -> None:
        super().__init__(llm)
        self.vocab = VocabProcessor(llm)
        self.number_decoder = NumberDecoder(llm, self.vocab)

    def tokenize(self, elements: List[str]) -> List[List[int]]:
        return [
            self.llm.encode(element + "|")
            for element in elements
        ]

    def get_allowed_token_ids(
        self,
        tokenized_elements: List[List[int]],
        generated_tokens: List[int]
    ) -> Set[int]:
        allowed_token_ids: Set[int] = set()

        for tokens in tokenized_elements:
            if len(generated_tokens) >= len(tokens):
                continue

            if tokens[:len(generated_tokens)] == generated_tokens:
                allowed_token_ids.add(tokens[len(generated_tokens)])

        return allowed_token_ids

    def generate_from_list(
        self,
        prompt_token_ids: List[int],
        elements: List[str],
    ) -> str:
        generated_tokens: List[int] = []

        tokenized_elements = self.tokenize(elements)

        while True:
            allowed_token_ids = self.get_allowed_token_ids(
                tokenized_elements,
                generated_tokens
            )

            if not allowed_token_ids:
                break

            input_ids = prompt_token_ids + generated_tokens
            logits = self.llm.get_logits(input_ids)

            next_token = self.get_best_token(
                logits,
                allowed_token_ids
            )

            generated_tokens.append(next_token)

            if generated_tokens in tokenized_elements:
                break

        return self.llm.decode(generated_tokens).removesuffix("|")

    def generate_function_name(
        self,
        prompt_token_ids: List[int],
        functions: List[FunctionDefinition],
    ) -> str:
        function_names = [
            function.name
            for function in functions
        ]

        return self.generate_from_list(prompt_token_ids, function_names)

    def generate_boolean(self, prompt_token_ids: List[int]) -> bool:
        result = self.generate_from_list(
            prompt_token_ids,
            ["true", "false"]
        )
        return result == "true"

    "word", "two words"

    def get_content(self, user_input: str) -> List[str]:
        split_user_input = user_input.split()
        result: List[str] = []
        word_id = 0

        while word_id < len(split_user_input):
            word = split_user_input[word_id]
            if (word[0]) in ["'", "\""]:
                i = 1
                while (word_id + i) < len(split_user_input):
                    next_word = split_user_input[word_id + i]
                    if next_word[-1] == word[0]:
                        result.append(
                            " ".join(
                                split_user_input[word_id: word_id + i + 1]
                            )[1:-1]
                        )
                        i += 1
                        break

                    i += 1

                word_id += i
            else:
                result.append(word)
                word_id += 1
    
        return result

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

            print(self.get_content(user_input))
            return self.generate_from_list(
                prompt_token_ids,
                self.get_content(user_input)
            )

        if parameter_type == "boolean":
            return self.generate_boolean(prompt_token_ids)

        raise CallMeMaybeError(f"Unsupported parameter type: {parameter_type}")
