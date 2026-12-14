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

STRING_PARAMETERS_INSTRUCTIONS = {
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
    ("fn_format_template", "template"): (
        "Return the complete template after 'Format template:'. "
        "Preserve placeholders such as {user}, quotation marks, spaces, and punctuation."
    ),
}
