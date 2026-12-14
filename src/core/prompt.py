import json
from typing import List, Dict

from src.settings import FREE_TEXT_PARAMETER_INSTRUCTIONS, STRING_PARAMETERS_INSTRUCTIONS
from src.core.models import FunctionDefinition


DECODING_SPECIFICATIONS = {
    "list": (
        "Extract exactly one value for the specified function parameter.\n"
        "Extract the argument; do not compute the function result.\n"
        "Preserve numeric values exactly; do not append extra digits.\n"
        "Place | immediately after the complete value.\n"
        "Use the meaning of the user request and the function definition "
        "to determine the correct value.\n"
        "Return only the parameter value followed immediately by '|'.\n"
        "The '|' character marks the end of the value.\n"
        "Do not return explanations or additional text.\n\n"
    ),
    "free": (
        "End the value immediately with a pipe (|). Output the value only.\n\n"
    ),
}

FREE_TEXT_EXAMPLES = {
    "regex": (
        ('Replace all integers in "A 17 B 22" with X', r"\d+"),
        ('Replace every vowel in "A blue sky" with a dash', "[AEIOUaeiou]"),
        ('Replace all vowels except for uppercase "A" in "A blue sky" with a dash', "[EIOUaeiou]"),
        ('In "The red car", substitute the word "red" with "blue"', r"\bred\b"),
        ('Replace all commas in "one,two,three" with an asterisk', ","),
    ),
    "replacement": (
        ('Replace all integers in "A 17 B 22" with X', "X"),
        ('Replace every vowel in "A blue sky" with a dash', "-"),
        ('In "The red car", substitute the word "red" with "blue"', "blue"),
        ('Replace all commas in "one,two,three" with an asterisk', "*"),
        ('Replace all dots in "one.two.three" with a space', " "),
        ('Remove all digits from "B2B"', ""),
    ),
}

TYPE_INSTRUCTIONS = {
    "number": (
        "The parameter type is number.\n"
        "Return only a numeric value.\n"
        "The value may be an integer or a decimal number.\n"
        "Convert written numbers to digits when necessary.\n"
        "Do not add quotes or any other text.\n"
    ),
    "integer": (
        "The parameter type is integer.\n"
        "Return only a whole number without a decimal point.\n"
        "Convert written numbers to digits when necessary.\n"
        "Do not add quotes or any other text.\n"
    ),
    "string": (
        "The parameter type is string.\n"
        "Return only the exact text value required by the parameter.\n"
        "Do not add quotes, labels, explanations, or extra words.\n"
    ),
    "boolean": (
        "The parameter type is boolean.\n"
        "Return only true| or false|.\n"
        "Infer the boolean value from the meaning of the user request.\n"
        "Do not return yes, no, 1, 0, or any explanation.\n"
    ),
}


def prompt_function_name_build(
    user_input: str,
    functions: List[FunctionDefinition]
) -> str:
    dumped_functions: List[Dict[str, object]] = []

    for function in functions:
        dumped_function = function.model_dump()
        dumped_functions.append(dumped_function)

    json_functions = json.dumps(dumped_functions, indent=2)

    return (
        "Choose exactly one function that best matches the user request.\n"
        "Use only a function from the provided list.\n"
        "Return only the selected function name followed immediately by '|'.\n"
        "The '|' character marks the end of the function name.\n"
        "Do not return explanations, spaces, or any additional text.\n"
        "Output format: function_name|\n\n"
        f"Available functions:\n{json_functions}\n\n"
        f"User request:\n{user_input}\n\n"
        "Selected function:\n"
    )


def prompt_parameters_build(
    user_input: str,
    parameter_name: str,
    parameter_type: str,
    function: FunctionDefinition,
) -> str:
    if parameter_type == "string" and parameter_name in FREE_TEXT_PARAMETER_INSTRUCTIONS:
        examples = "\n".join(
            f"{request}\n{parameter_name}:\n{value}|"
            for request, value in FREE_TEXT_EXAMPLES[parameter_name]
        )
        return (
            f"{FREE_TEXT_PARAMETER_INSTRUCTIONS[parameter_name]} "
            f"{DECODING_SPECIFICATIONS['free']}"
            f"{examples}\n{user_input}\n{parameter_name}:\n"
        )

    json_function = json.dumps(
        function.model_dump(),
        indent=2,
    )

    if parameter_type not in TYPE_INSTRUCTIONS:
        type_instruction = (
            f"The parameter type is {parameter_type}.\n"
            "Return only the value followed immediately by '|'.\n"
        )
    else:
        type_instruction = TYPE_INSTRUCTIONS[parameter_type]

    if (function.name, parameter_name) in STRING_PARAMETERS_INSTRUCTIONS:
        type_instruction += (
            "Parameter instructions:\n"
            + STRING_PARAMETERS_INSTRUCTIONS[(function.name, parameter_name)]
            + "\n"
        )

    return (
        f"{DECODING_SPECIFICATIONS['list']}"
        f"{type_instruction}\n"
        f"Function definition:\n{json_function}\n\n"
        f"User request:\n{user_input}\n\n"
        f"Parameter name: {parameter_name}\n"
        f"Parameter type: {parameter_type}\n\n"
        f"Return the value for parameter `{parameter_name}` now: "
    )
