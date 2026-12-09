"""Constrained decoding of values selected from a list of candidates."""

from typing import List, Set

from src.core.decoders.base_decoder import DecoderBase
from src.core.models import FunctionDefinition


class ListDecoder(DecoderBase):
    """Select function names, booleans and text from candidate lists."""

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

    def get_content(self, user_input: str) -> List[str]:
        """Split on whitespace, keeping quoted text as a single element."""
        words = iter(user_input.split())
        result: List[str] = []

        for word in words:
            if word[0] not in ("'", '"'):
                result.append(word)
                continue

            quote = word[0]
            quoted_words = [word]

            if len(word) == 1 or not word.endswith(quote):
                for next_word in words:
                    quoted_words.append(next_word)
                    if next_word.endswith(quote):
                        break
                else:
                    break  # Ignore unfinished quoted text.

            result.append(" ".join(quoted_words)[1:-1])

        return result
