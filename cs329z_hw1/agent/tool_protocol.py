"""Text protocol for tool calls: how tools are shown to the model and how a
call is written.

A call is one JSON object, {"name": ..., "arguments": {...}}, between
TOOL_CALL_OPEN and TOOL_CALL_CLOSE. render_tools teaches the model this
format; the parser and formatter for the same format live here too.
"""

from __future__ import annotations

import json
import re

from cs329z_hw1.types import ParsedResponse, ToolCall

TOOL_CALL_OPEN = "<tool_call>"
TOOL_CALL_CLOSE = "</tool_call>"

NO_TOOLS_TEXT = "No tools are available; answer directly."

# Raw string: the backslashes in the example call must reach the model as-is.
_HEADER = r"""# Tools

In this conversation you call tools by writing text. A program reads each of your replies. When a reply contains a tool call in the format below, the program runs that tool on the user's behalf and sends you its result in the next message. The tools listed below are available to you now through this format.

When to call a tool:
- If the user's request matches a tool's description, call that tool. Do not answer from memory, refuse, or say you cannot access the tool: writing the tool call is how you access it.
- The tools work on the user's own systems and data, and the user is allowed to use them. Use the matching tool for whatever the request asks.
- Answer without a tool call only when no listed tool fits the request.

To call a tool, write exactly this format:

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


def format_tool_call(text: str, call: ToolCall) -> str:
    """Write an assistant reply in this protocol: ``text`` stripped, then the
    call as {"name": ..., "arguments": ...} between TOOL_CALL_OPEN and
    TOOL_CALL_CLOSE.

    parse_response(format_tool_call(text, call)) returns call.name, args
    equal to call.args with their JSON types, and text.strip(). Arguments are
    JSON-encoded, so any string value round-trips, including one that holds
    a formatted call. ``text`` must not itself contain TOOL_CALL_OPEN.
    ``call`` is not modified.
    """
    body = json.dumps({"name": call.name, "arguments": call.args}, ensure_ascii=False)
    block = f"{TOOL_CALL_OPEN}\n{body}\n{TOOL_CALL_CLOSE}"
    text = text.strip()
    return f"{text}\n{block}" if text else block


# strict=False accepts raw line breaks inside JSON strings, a common model slip.
_DECODER = json.JSONDecoder(strict=False)
# A Markdown fence the model wrapped around the call, despite being told not to.
_FENCE_BEFORE = re.compile(r"```[\w-]*\s*$")
_FENCE_AFTER = re.compile(r"^\s*```")

_FORMAT_HINT = (
    f'Write exactly one call as {TOOL_CALL_OPEN}{{"name": "TOOL_NAME", '
    f'"arguments": {{...}}}}{TOOL_CALL_CLOSE}.'
)


def parse_response(reply: str) -> ParsedResponse:
    """Split one model reply into its text and at most one tool call.

    The call starts at the first TOOL_CALL_OPEN. Its JSON object is read with
    a JSON decoder, not by searching for TOOL_CALL_CLOSE, so an argument may
    itself contain a complete formatted call. After the object comes
    TOOL_CALL_CLOSE, or the end of the reply (a missing or cut-off end marker
    still gives the complete call).

    Returns ParsedResponse(text, tool_call, error):
    * no TOOL_CALL_OPEN: the whole reply is text; tool_call and error None.
    * one well-formed call: text is the reply without the call, stripped;
      error None.
    * malformed JSON (including a reply cut inside the call), a JSON value
      that is not {"name": str, "arguments": object}, unexpected text before
      the end marker, or a second call: tool_call None and error a non-empty
      message the model can act on.
    Never raises.
    """
    try:
        return _parse(reply)
    except Exception as exc:  # last resort: report, never raise
        text = reply.strip() if isinstance(reply, str) else ""
        return ParsedResponse(text=text, error=f"Could not parse the reply ({type(exc).__name__}: {exc}).")


def _parse(reply: str) -> ParsedResponse:
    if not isinstance(reply, str):
        return ParsedResponse(text="", error="The reply is not a string.")

    start = reply.find(TOOL_CALL_OPEN)
    if start == -1:
        return ParsedResponse(text=reply.strip())
    before = reply[:start]

    # Let the decoder find where the call's JSON ends.
    pos = _skip_whitespace(reply, start + len(TOOL_CALL_OPEN))
    try:
        obj, end = _DECODER.raw_decode(reply, pos)
    except json.JSONDecodeError as exc:
        return _error(before, f"The tool call is not complete, valid JSON ({exc.msg}). {_FORMAT_HINT}")

    call, problem = _to_call(obj)
    if call is None:
        return _error(before, f"{problem} {_FORMAT_HINT}")

    rest = reply[end:].lstrip()
    if rest.startswith(TOOL_CALL_CLOSE):
        after = rest[len(TOOL_CALL_CLOSE):]
    elif TOOL_CALL_CLOSE.startswith(rest):  # end marker missing or cut off
        after = ""
    else:
        return _error(before, f"Unexpected text after the tool call's JSON; end the call with {TOOL_CALL_CLOSE}.")

    if TOOL_CALL_OPEN in after:
        return _error(before, f"The reply contains more than one tool call. {_FORMAT_HINT}")

    if _FENCE_BEFORE.search(before) and _FENCE_AFTER.match(after):
        before = _FENCE_BEFORE.sub("", before)
        after = _FENCE_AFTER.sub("", after)
    return ParsedResponse(text=_join(before, after), tool_call=call)


def _to_call(obj: object) -> tuple[ToolCall | None, str]:
    """The ToolCall in a decoded JSON value, or None and the reason."""
    if not isinstance(obj, dict):
        return None, 'The tool call must be a JSON object with "name" and "arguments".'
    name = obj.get("name")
    if not isinstance(name, str) or not name.strip():
        return None, 'The tool call needs a "name" string.'
    args = obj.get("arguments", {})
    if isinstance(args, str):  # arguments sent as a JSON-encoded string
        try:
            args = json.loads(args)
        except json.JSONDecodeError:
            pass
    if not isinstance(args, dict):
        return None, '"arguments" must be a JSON object.'
    return ToolCall(name=name, args=args), ""


def _skip_whitespace(text: str, pos: int) -> int:
    while pos < len(text) and text[pos].isspace():
        pos += 1
    return pos


def _join(before: str, after: str) -> str:
    return "\n".join(part for part in (before.strip(), after.strip()) if part)


def _error(before: str, message: str) -> ParsedResponse:
    return ParsedResponse(text=before.strip(), error=message)
