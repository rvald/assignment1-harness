"""Problem (priority): the steps behind ``adapters.run_priority``."""

from __future__ import annotations

from typing import Optional

from cs329z_hw1.types import Email, Message


def validate_email(email: object) -> Optional[str]:
    """Return None if ``email`` can be classified, else a non-empty reason.

    Valid means: a dict with every Email key, each of its declared type, and
    a subject or body with non-whitespace text. An empty subject, an empty
    ``to``, a None ``reply_to`` and extra keys are all valid. Accepts any
    value, never raises, and does not modify ``email``.
    """
    raise NotImplementedError


def build_messages(email: Email) -> list[Message]:
    """Build the classification prompt for an email that passed validate_email.

    Pure: no model call, does not modify ``email``, same email gives the same
    messages.
    """
    raise NotImplementedError
