from pathlib import Path

PROMPTS_PATH = Path("data/input/function_calling_tests.json")
FUNCTIONS_PATH = Path("data/input/functions_definition.json")

STRING_PARAMETERS_INSTRUCTIONS = {
    ("fn_substitute_string_with_regex", "source_string"): (
        "Return the complete original text to be modified. "
        "Preserve spaces and punctuation."
    ),
    ("fn_substitute_string_with_regex", "regex"): (
        "Return a Python regular expression matching the text or category "
        "the user asks to replace. Derive the regex if it is not written literally."
    ),
    ("fn_substitute_string_with_regex", "replacement"): (
        "Return only the replacement text requested after words such as 'with' or 'to'."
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
