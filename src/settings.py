from pathlib import Path

PROMPTS_PATH = Path("data/input/function_calling_tests.json")
FUNCTIONS_PATH = Path("data/input/functions_definition.json")

FREE_TEXT_PARAMETER_INSTRUCTIONS = {
    "regex": "Write the Python regex that matches what the request asks to replace.",
    "replacement": (
        "Write the text to insert for each match. "
        "Convert named symbols to literal characters."
    ),
}

PARAMETER_INSTRUCTIONS = {
    ("fn_get_square_root", "a"): (
        "Copy the value being square-rooted. "
        "For 'square root of 81', the input argument is 81."
    ),
    ("fn_multiply_numbers", "a"): (
        "Copy the first factor, in the order the two numbers appear in the request."
    ),
    ("fn_multiply_numbers", "b"): (
        "Copy the second factor, in the order the two numbers appear in the request."
    ),
    ("fn_substitute_string_with_regex", "source_string"): (
        "Return the complete original text to be modified. "
        "Preserve spaces and punctuation."
    ),
    ("fn_execute_sql_query", "query"): (
        "Return the complete SQL query, including spaces, punctuation, and SQL keywords."
    ),
    ("fn_execute_sql_query", "database"): (
        "Return only the database name."
        "Example: system|"
    ),
    ("fn_read_file", "path"): (
        "Copy the entire file path exactly, including drive letters, colons, "
        "slashes, and backslashes."
    ),
    ("fn_read_file", "encoding"): (
        "Copy the name of the requested text encoding, in full, "
        "including any hyphens and digits."
    ),
    ("fn_format_template", "template"): (
        "Return the complete template after 'Format template:'. "
        "Preserve placeholders such as {user}, quotation marks, spaces, and punctuation."
    ),
}
