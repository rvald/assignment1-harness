"""Problem (daily_digest): the steps behind ``adapters.run_daily_digest``."""

from __future__ import annotations

from cs329z_hw1.types import LMCallable

# The longest digest the live tests accept, counted as len(digest.split()).
MAX_WORDS = 300


def write_digest(emails: list, lm: LMCallable) -> str:
    """Writes a morning summary of one day's emails for their recipient.

    An email is kept if ``validate_email`` accepts it and
    ``classify(email, lm)`` does not give it the category ``"ignore"``
    (``"unknown"`` is kept, like ``"normal"``). A summary request is a
    call to ``lm`` that ``classify`` does not make. A usable summary is a
    str that ``lm`` returns for a summary request, with non-whitespace text
    and at most ``MAX_WORDS`` words, counted as ``len(text.split())``.

    Its only effect is calling ``lm``, at most ``2 * n + 2`` times, where
    ``n`` is the number of values in ``emails`` that ``validate_email``
    accepts. Never raises ``Exception``. Does not modify ``emails`` or any
    value in it, and keeps no state between calls. If ``lm`` gives equal
    replies to equal messages, it sends the same messages and returns the
    same str.

    Args:
        emails: A list of any values, possibly empty.
        lm: Takes a list of ``{"role", "content"}`` messages and returns a
            str or raises. Must be safe to call from several threads at
            once.

    Returns:
        A str with non-whitespace text.

        If some email is kept, ``lm`` gets at least one summary request.
        Each summary request contains the subject of every kept email, and
        is the same whether or not ``emails`` also holds emails that are
        not kept. Each summary request shows which kept emails are
        classified ``"urgent"``: changing whether a kept email is classified
        urgent changes it. If ``lm`` returns a usable summary, the result is
        one of the usable summaries it returned, unchanged.
    """
    raise NotImplementedError
