"""Problem (daily_digest): the steps behind ``adapters.run_daily_digest``."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import Optional

from cs329z_hw1.llm import OutputTruncated
from cs329z_hw1.pipelines.priority import EMPTY_REPLY, NO_BODY, NO_SUBJECT, classify, validate_email
from cs329z_hw1.types import LMCallable, Message

# The longest digest the live tests accept, counted as len(digest.split()).
MAX_WORDS = 300
# The length the prompt asks for, below MAX_WORDS to leave a margin.
TARGET_WORDS = 220
# Each body is cut to this many words in the prompt; the names the digest must
# give are in the subjects, and some archive bodies run to thousands of words.
BODY_WORDS = 120
# Classification calls run at most this many at a time.
POOL_SIZE = 8

# Returned without a model call when no email is kept.
NOTHING_TODAY = "Nothing in today's email needs your attention."

# First draft, to be tuned against the live digest tests.
SYSTEM_PROMPT = f"""\
You write the morning email digest for a busy employee. The user message lists \
the emails from one day that are worth their attention. Items marked urgent \
come first; emails in the same thread are grouped into one item.

Write the digest in plain text:
- First a line "Urgent:", then one short line per urgent item that names the \
company, project or site it is about, exactly as the email writes it, and says \
what is needed. If there is no urgent item, write "Urgent: none".
- Then a line "Also today:", and a brief summary of the other work items, \
grouping similar ones. Keep names as the emails write them; leave out minor \
details. Leave out social events, company-wide announcements and newsletters \
entirely, without naming them, and do not end with a catch-all list of the \
remaining subjects.
- Use only what the emails say. No greeting, no preamble, no sign-off.
- At most {TARGET_WORDS} words in total. This limit is strict."""


def _retry_prompt(words: int) -> str:
    if words == 0:
        return "Your reply was empty. Write the digest now, following the instructions."
    return (
        f"That digest is {words} words long or was cut off; the hard limit is {MAX_WORDS}. "
        f"Rewrite it in at most {TARGET_WORDS} words. Keep every urgent item and the "
        "company, project or site it names; shorten or merge the other items."
    )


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
    # classify gives "unknown" both for an email validate_email rejects (dropped:
    # nothing to summarize) and for a valid one the model gave no label (kept, like
    # normal), so the rejected ones are filtered here, where the two can be told apart.
    accepted = [email for email in emails if validate_email(email) is None]
    if accepted:
        with ThreadPoolExecutor(max_workers=min(POOL_SIZE, len(accepted))) as pool:
            results = list(pool.map(lambda email: classify(email, lm), accepted))
    else:
        results = []
    kept = [(email, r["category"]) for email, r in zip(accepted, results) if r["category"] != "ignore"]
    if not kept:
        return NOTHING_TODAY

    items = _threads(kept)
    messages: list[Message] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": _render(items)},
    ]
    replies: list[str] = []
    for attempt in range(2):
        try:
            reply: Optional[str] = lm(messages)
            text = reply
        except OutputTruncated as exc:
            reply, text = None, exc.text
        except Exception:  # never raise: budget, missing key, network, ...
            break
        if reply is not None:
            if _usable(reply):
                return reply
            if reply.strip():
                replies.append(reply)
        if attempt == 0:
            shown = text if text and text.strip() else EMPTY_REPLY
            words = len(text.split()) if text else 0
            messages = messages + [
                {"role": "assistant", "content": shown},
                {"role": "user", "content": _retry_prompt(words)},
            ]
    return replies[-1] if replies else _fallback(items)


def _usable(reply: object) -> bool:
    return isinstance(reply, str) and bool(reply.strip()) and len(reply.split()) <= MAX_WORDS


def _threads(kept: list[tuple[dict, str]]) -> list[tuple[bool, list[tuple[dict, str]]]]:
    """Groups the kept emails by thread: (urgent, [(email, category), ...]),
    urgent threads first, each group in order of its earliest email, and the
    emails of a thread in date order. Ties keep the order of ``kept``."""
    threads: dict[str, list[tuple[dict, str]]] = {}
    for email, category in kept:
        threads.setdefault(email["thread_id"], []).append((email, category))
    items = []
    for members in threads.values():
        members = sorted(members, key=lambda m: m[0]["date"])
        items.append((any(c == "urgent" for _, c in members), members))
    return sorted(items, key=lambda item: (not item[0], item[1][0][0]["date"]))


def _render(items: list[tuple[bool, list[tuple[dict, str]]]]) -> str:
    """The user message: one block per thread, one entry per email, each
    entry with its own classification."""
    blocks = []
    for n, (urgent, members) in enumerate(items, 1):
        lines = [f"Item {n} ({'urgent' if urgent else 'not urgent'})"]
        for email, category in members:
            body = email["body"].split()
            shown = " ".join(body[:BODY_WORDS]) + (" [...]" if len(body) > BODY_WORDS else "")
            lines += [
                f"- Email classified {'urgent' if category == 'urgent' else 'not urgent'}",
                "  From: " + email["from"],
                "  Date: " + email["date"],
                "  Subject: " + (email["subject"] if email["subject"].strip() else NO_SUBJECT),
                "  Body: " + (shown or NO_BODY),
            ]
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def _fallback(items: list[tuple[bool, list[tuple[dict, str]]]]) -> str:
    """A digest written without the model, for when it gave no usable text."""
    urgent = [
        email["subject"].strip() or NO_SUBJECT
        for is_urgent, members in items if is_urgent
        for email, category in members if category == "urgent"
    ]
    others = sum(len(members) for _, members in items) - len(urgent)
    text = "The summary could not be written today."
    if urgent:
        text += " Urgent: " + "; ".join(urgent) + "."
    if others:
        text += f" {others} other email{'s' if others != 1 else ''} may need a look."
    return text
