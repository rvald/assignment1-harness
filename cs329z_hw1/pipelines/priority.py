"""Problem (priority): the steps behind ``adapters.run_priority``."""

from __future__ import annotations

from typing import Optional

from cs329z_hw1.types import Email, Message

_STR_FIELDS = ("id", "thread_id", "from", "date", "subject", "body")
_REQUIRED_KEYS = _STR_FIELDS + ("reply_to", "to")


def validate_email(email: object) -> Optional[str]:
    """Return None if ``email`` can be classified, else a non-empty reason.

    Valid means: a dict with every Email key, each of its declared type, and
    a subject or body with non-whitespace text. An empty subject, an empty
    ``to``, a None ``reply_to`` and extra keys are all valid. Accepts any
    value, never raises, and does not modify ``email``.
    """
    if not isinstance(email, dict):
        return f"email must be a dict, got {type(email).__name__}"

    missing = [key for key in _REQUIRED_KEYS if key not in email]
    if missing:
        return f"missing field(s): {', '.join(missing)}"

    for key in _STR_FIELDS:
        if not isinstance(email[key], str):
            return f"field {key!r} must be a str, got {type(email[key]).__name__}"
    if email["reply_to"] is not None and not isinstance(email["reply_to"], str):
        return f"field 'reply_to' must be a str or None, got {type(email['reply_to']).__name__}"
    if not isinstance(email["to"], list) or not all(isinstance(a, str) for a in email["to"]):
        return "field 'to' must be a list of str"

    if not (email["subject"].strip() or email["body"].strip()):
        return "no subject or body to classify"
    return None


def build_messages(email: Email) -> list[Message]:
    """Build the classification prompt for an email that passed validate_email.

    Pure: no model call, does not modify ``email``, same email gives the same
    messages.
    """
    raise NotImplementedError
