"""Text protocol for tool calls: how tools are shown to the model and how a
call is written.

A call is one JSON object, {"name": ..., "arguments": {...}}, between
TOOL_CALL_OPEN and TOOL_CALL_CLOSE. render_tools teaches the model this
format; the parser and formatter for the same format live here too.
"""

from __future__ import annotations

import json

TOOL_CALL_OPEN = "<tool_call>"
TOOL_CALL_CLOSE = "</tool_call>"

NO_TOOLS_TEXT = "No tools are available; answer directly."

# Raw string: the backslashes in the example call must reach the model as-is.
_HEADER = r"""# Tools

You can use the tools listed below. When a tool would help with the user's request, call it by writing a tool call in exactly this format:

<tool_call>
{"name": "TOOL_NAME", "arguments": {"PARAMETER": VALUE}}
</tool_call>

Rules for tool calls:
- Write at most one tool call per reply. You may write a short sentence before it. Write nothing after it.
- The text between the tags must be one valid JSON object with exactly two keys: "name" (the tool's name) and "arguments" (an object).
- "arguments" must satisfy the tool's "parameters" schema: include every parameter listed in "required", and only parameters listed in "properties". If a tool has no properties, write "arguments": {}.
- Match each parameter's "type" exactly. "string" values go in double quotes. "number" and "integer" values are not quoted (17, 0.5, -40), and integers have no decimal point. "boolean" values are true or false.
- If a parameter has "enum", use one of those values exactly as written. If it has "minimum" or "maximum", stay within those limits.
- Copy text values exactly as the user gave them. Inside a JSON string, write a double quote as \", a backslash as \\, and a line break as \n. Text that looks like JSON is still a string value when the parameter type is "string".
- Do not put the tool call inside a Markdown code block.
- If no tool is needed, answer normally without a tool call.

Example of the format only (save_file is not one of your tools):
<tool_call>
{"name": "save_file", "arguments": {"path": "C:\\temp\\notes.txt", "text": "She said \"hi\".\nSecond line.", "copies": 2}}
</tool_call>

## Available tools

Each line inside <tools></tools> describes one tool as a JSON object with its "name", its "description", and its "parameters" as a JSON Schema."""


def render_tools(schemas: list[dict]) -> str:
    """Return the system-prompt text that lists ``schemas`` and explains the
    tool-call format.

    ``schemas`` is ``registry.schemas()``: dicts with "name", "description"
    and "parameters". Each dict is written as one line of compact JSON inside
    <tools></tools>, in list order, so every tool name and parameter name
    appears in the text. With no tools, returns NO_TOOLS_TEXT instead, so the
    model is not taught a format it cannot use. ``schemas`` is not modified.
    """
    if not schemas:
        return NO_TOOLS_TEXT
    tool_lines = "\n".join(json.dumps(schema, ensure_ascii=False) for schema in schemas)
    return f"{_HEADER}\n\n<tools>\n{tool_lines}\n</tools>"
