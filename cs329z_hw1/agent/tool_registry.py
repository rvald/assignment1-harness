
from __future__ import annotations
from typing import Any

from cs329z_hw1.types import ToolResult, ToolSpec
from jsonschema import Draft202012Validator
from jsonschema.exceptions import best_match

class ToolRegistry:

    def __init__(self, tools: list[ToolSpec]) -> None:
        self.tools: list[ToolSpec] = tools

    def schemas(self) -> list[dict]:
        tool_schemas: list[dict] = []
        for tool in self.tools:
            schema: dict[str, Any] = {
                "name": tool.name,
                "description": tool.description,
                "parameters": tool.parameters
            }

            tool_schemas.append(schema)

        return tool_schemas

    def validate(self, name: str, args: dict) -> ToolResult | None:
        # Search every tool first; only decide "unknown" once the search is done.
        spec = next((tool for tool in self.tools if tool.name == name), None)
        if spec is None:
            available = ", ".join(tool.name for tool in self.tools) or "none"
            return ToolResult(
                "unknown_tool",
                f"Unknown tool {name!r}. Available tools: {available}.",
            )

        # best_match picks the most relevant schema violation, or None if args are valid.
        try:
            error = best_match(Draft202012Validator(spec.parameters).iter_errors(args))
        except Exception as exc:  # e.g. a malformed schema: report it, never raise
            return ToolResult(
                "invalid_args",
                f"Could not validate arguments for {name!r}: {exc}",
            )

        if error is not None:
            where = "/".join(str(part) for part in error.absolute_path) or "arguments"
            return ToolResult(
                "invalid_args",
                f"Invalid arguments for {name!r} at {where}: {error.message}",
            )

        return None

    def execute(self, name: str, args: dict) -> ToolResult:
        rejection = self.validate(name, args)
        if rejection: return rejection           # fn is never called
        # validate() returned None, so the tool exists: no default needed, and
        # spec is typed ToolSpec rather than ToolSpec | None.
        spec = next(tool for tool in self.tools if tool.name == name)
        try:
            value = spec.fn(**args)              # called exactly once
        except Exception as e:
            return ToolResult(
                "tool_error",
                f"Tool {name!r} raised {type(e).__name__}: {e}",
            )
        return ToolResult("ok", str(value))      # exactly str(value), nothing added
        