"""Tests for problem (daily_digest)."""

from __future__ import annotations

import copy
import json
import threading
from concurrent.futures import ThreadPoolExecutor

# pyrefly: ignore[missing-import]
import pytest

from cs329z_hw1.llm import OutputTruncated, ScriptedLM
from cs329z_hw1 import adapters
from cs329z_hw1.pipelines.digest import MAX_WORDS as SUMMARY_MAX_WORDS, write_digest
from cs329z_hw1.pipelines.priority import build_messages, validate_email
from tests.conftest import eval_slice
from tests.helpers import contains, contains_any, load_fixture

MAX_WORDS = 300  # the live tests check the length of what the model wrote


def make_email(n: int, subject: str, body: str, thread: int | None = None, reply_to=None) -> dict:
    return {
        "id": f"em-9{n:04d}",
        "thread_id": f"th-9{(thread or n):04d}",
        "reply_to": reply_to,
        "from": f"person{n}@cardinal.example",
        "to": ["sam.lee@cardinal.example"],
        "date": f"2001-05-14T{8 + n:02d}:00:00Z",
        "subject": subject,
        "body": body,
    }


DAY = [
    make_email(1, "Outage at the Topock compressor", "Sam, call me before 9. We need a decision."),
    make_email(2, "", "Here is our forecast\n\n "),
    make_email(3, "RE: Outage at the Topock compressor", "Any update?", thread=1, reply_to="em-90001"),
    make_email(4, "50% off toner this week only", "Click here for deals."),
    make_email(5, "", ""),
    make_email(6, "Lunch Thursday?", "Are you free?"),
]

LONG_REPLY = " ".join(f"word{i}" for i in range(500))

REPLIES = {
    "500_words": LONG_REPLY,
    "500_words_on_many_lines": LONG_REPLY.replace(" ", "\n"),
    "one_word": "urgent",
    "empty": "",
    "garbage": "%%% <<>> {]",
}


def check_digest(digest, context: str) -> None:
    assert isinstance(digest, str), (
        f"run_daily_digest should return a string, got {type(digest).__name__}. {context}"
    )


@pytest.mark.parametrize("name", list(REPLIES))
def test_returns_a_string_for_any_reply(name):
    """The scripted model gives the same reply to every call, including a
    500-word one and an empty one. The digest is a string, whatever its
    length: the length limit applies to what the real model writes (live
    tests), and is met by the prompt, not by cutting the text."""
    lm = ScriptedLM([REPLIES[name]], repeat_last=True)
    # pyrefly: ignore[bad-argument-type]
    digest = adapters.run_daily_digest(DAY, lm)
    check_digest(digest, f"Every model call was answered with the {name!r} scripted reply.")


def test_empty_day():
    lm = ScriptedLM([LONG_REPLY], repeat_last=True)
    digest = adapters.run_daily_digest([], lm)
    check_digest(digest, "The input was an empty list of emails.")


def test_blank_subjects_and_bodies():
    blank = [make_email(n, "", "" if n % 2 else "   \n") for n in range(1, 5)]
    lm = ScriptedLM(["normal"], repeat_last=True)
    # pyrefly: ignore[bad-argument-type]
    digest = adapters.run_daily_digest(blank, lm)
    check_digest(digest, "Every email had a blank subject and a blank body.")


def test_emails_are_not_modified():
    day = [dict(email, to=list(email["to"])) for email in DAY]
    before = [dict(email, to=list(email["to"])) for email in day]
    # pyrefly: ignore[bad-argument-type]
    adapters.run_daily_digest(day, ScriptedLM(["normal"], repeat_last=True))
    assert day == before, "run_daily_digest should not change the emails it is given."


# Testing strategy for write_digest
#
# The contract: an email is kept if validate_email accepts it and classify does
# not give it "ignore" ("unknown" is kept, like "normal"). A summary request is
# a model call that classify does not make. A usable summary is a str returned
# for a summary request, with non-whitespace text and at most MAX_WORDS words
# (len(text.split())). If some email is kept, there is at least one summary
# request. Each summary request contains the subject of every kept email, is
# the same whether or not the emails that are not kept are in the list, and
# changes when a kept email's classification changes between urgent and not
# urgent. If the model returns a usable summary, the result is one of the
# usable summaries, unchanged; in every case the result is a str with
# non-whitespace text. There are at most 2n + 2 model calls, where n is the
# number of emails validate_email accepts. The emails are not modified, and
# equal emails with equal replies give equal calls and an equal result.
#
# The fake model answers each call from its messages, because classification
# runs concurrently and the order of calls is not fixed. A call whose first two
# messages equal build_messages(email) is classify's call for that email (its
# retry starts with the same two messages); it gets that email's next scripted
# classification reply. Every other call is a summary request; it gets the next
# scripted summary reply. Past the end of a script, its last entry repeats.
#
# Whether a summary request is retried after an unusable reply is not
# promised, so a case whose first summary reply is not usable states no
# expected result (None) and only checks that a usable summary the model
# returned, if any, is the result. With nothing kept, whether there is a
# summary request is not promised either.
#
# partition on len(emails): 0, 1, >1
# partition on accepted values: does not apply (empty list), all, some, none
# partition on rejected values: does not apply (none rejected), only blank email dicts, includes a non-dict
# partition on labels of accepted emails: does not apply (none accepted), no ignore, some ignore, all ignore
# partition on urgent among kept emails: does not apply (none kept), none, some, all
# partition on how classify labels: all on the first reply, some on its retry, some unknown
# partition on threads: does not apply (fewer than 2 emails), all distinct, an urgent and a not-urgent
#     kept email share one, a kept and an ignore email share one
# partition on kept subjects: does not apply (none kept), all non-blank without { } or %, one blank,
#     one with { } and % (which a str.format-based prompt would break on)
# partition on accepted emails vs a classification pool of 8 threads: does not apply (none accepted),
#     at most 8, more than 8 (where completion order varies)
# partition on the first summary reply: does not apply (no request), usable with fewer than MAX_WORDS words,
#     exactly MAX_WORDS words, MAX_WORDS + 1 words, "", only whitespace, raises OutputTruncated,
#     raises an Exception that is not a RuntimeError
# partition on the second summary reply: does not apply (first usable, or no request), usable, not usable
#
# The base case covers one subdomain of every partition. Each other case
# changes one input from the base to cover one more subdomain.


def label(category: str) -> str:
    """A classification reply that states ``category``."""
    return json.dumps({"category": category, "reason": "scripted"})


NO_LABEL = "maybe later"  # names none of the labels, so it states none


def raising(exc):
    """A script entry whose model call raises ``exc``."""

    def entry(messages):
        raise exc

    return entry


URGENT = make_email(1, "Outage at the Orlin compressor", "Sam, call me before 9. Orlin is down.")
NORMAL = make_email(2, "Lunch Thursday?", "Are you free at noon?")
IGNORE = make_email(3, "ZephyrToner: half-price cartridges", "This week only. Reply STOP to unsubscribe.")
BLANK = make_email(6, "", " \n")

SUMMARY = "Urgent: the Orlin compressor is down; call before 9. Also: lunch Thursday."
WORDS_AT_LIMIT = "  ".join(f"w{i}" for i in range(SUMMARY_MAX_WORDS))  # double spaces
WORDS_OVER_LIMIT = "\n".join(f"w{i}" for i in range(SUMMARY_MAX_WORDS + 1))  # one word per line

BASE = {
    "emails": [URGENT, NORMAL, IGNORE],
    # email id -> that email's classification replies, in order
    "replies": {URGENT["id"]: [label("urgent")], NORMAL["id"]: [label("normal")], IGNORE["id"]: [label("ignore")]},
    "summaries": [SUMMARY],
    "kept": [URGENT["id"], NORMAL["id"]],  # ids of the emails the contract keeps
    "n_valid": 3,  # emails validate_email accepts
    "expected": SUMMARY,  # the result, or None where the contract leaves it open
    "absent": ["ZephyrToner", "cartridges"],  # words only an email that is not kept contains
}


def vary(**changes) -> tuple:
    """The base case's fields with ``changes`` applied, in the test's
    parameter order. Replies given here replace the base replies of those
    emails; the others keep theirs."""
    case = dict(BASE, **changes)
    case["replies"] = {**BASE["replies"], **changes.get("replies", {})}
    return tuple(case[k] for k in ("emails", "replies", "summaries", "kept", "n_valid", "expected", "absent"))


MANY = [make_email(10 + i, f"Invoice {100 + i} needs a cost code", "Which code?") for i in range(20)]
THREAD_REPLY = make_email(4, "Crew dispatched, on site by 10", "We are on it.", thread=1, reply_to=URGENT["id"])
THREAD_AD = make_email(5, "Pennyroyal raffle tickets", "Buy now!", thread=2, reply_to=NORMAL["id"])


class DigestModel:
    """The fake model: answers classify's calls per email and every other
    call (a summary request) from the summary script."""

    def __init__(self, emails, replies, summaries):
        self.prefixes = [(build_messages(e), e["id"]) for e in emails if validate_email(e) is None]
        self.replies = replies
        self.summaries = summaries
        self.lock = threading.Lock()
        self.classify_count: dict = {}
        self.summary_requests: list = []
        self.summary_replies: list = []

    def __call__(self, messages):
        for prefix, email_id in self.prefixes:
            if messages[:2] == prefix:
                with self.lock:
                    i = self.classify_count.get(email_id, 0)
                    self.classify_count[email_id] = i + 1
                script = self.replies[email_id]
                return self.answer(script[min(i, len(script) - 1)], messages)
        with self.lock:
            i = len(self.summary_requests)
            self.summary_requests.append(copy.deepcopy(messages))
        reply = self.answer(self.summaries[min(i, len(self.summaries) - 1)], messages)
        with self.lock:
            self.summary_replies.append(reply)
        return reply

    @staticmethod
    def answer(entry, messages):
        return entry(messages) if callable(entry) else entry


def run_digest(emails, replies, summaries):
    """(result, ScriptedLM, DigestModel) for one write_digest call."""
    fake = DigestModel(emails, replies, summaries)
    lm = ScriptedLM([fake], repeat_last=True)
    # pyrefly: ignore[bad-argument-type]
    return write_digest(emails, lm), lm, fake


def request_text(messages) -> str:
    return "\n".join(m["content"] for m in messages)


def is_usable(text) -> bool:
    return isinstance(text, str) and bool(text.strip()) and len(text.split()) <= SUMMARY_MAX_WORDS


def kept_emails(emails, kept):
    return [e for e in emails if isinstance(e, dict) and e.get("id") in kept]


def check_result_text(result):
    """The result is a str with non-whitespace text."""
    assert isinstance(result, str), f"write_digest should return a str, got {type(result).__name__}"
    assert result.strip(), f"the digest should have non-whitespace text, got {result!r}"


def check_result(result, expected):
    """The result equals the case's expected digest, where one is stated."""
    if expected is not None:
        assert result == expected, f"expected the usable summary unchanged: {expected[:80]!r}, got {result[:80]!r}"


def check_usable_rule(fake, result):
    """If the model returned a usable summary, the result is one of them."""
    usable = [r for r in fake.summary_replies if is_usable(r)]
    if usable:
        assert result in usable, f"the model returned usable summaries {usable!r}, but the result is {result[:80]!r}"


def check_summary_requested(fake, kept):
    """Some email is kept, so the model gets at least one summary request."""
    if kept:
        assert fake.summary_requests, f"emails {kept} are kept, but the model got no summary request"


def check_subjects(fake, emails, kept):
    """Each summary request contains the subject of every kept email."""
    for i, request in enumerate(fake.summary_requests):
        text = request_text(request)
        for email in kept_emails(emails, kept):
            assert email["subject"] in text, (
                f"summary request {i} lacks the subject {email['subject']!r} of kept email {email['id']}"
            )


def check_not_kept_no_effect(emails, replies, summaries, kept, fake):
    """The summary requests are the same when the emails that are not kept
    are removed from the list."""
    _, _, only_kept = run_digest(kept_emails(emails, kept), replies, summaries)
    assert only_kept.summary_requests == fake.summary_requests, (
        "removing the emails that are not kept changed the summary requests"
    )


def check_ignore_not_sent(fake, absent):
    """No summary request contains a word that only emails that are not kept
    contain."""
    for i, request in enumerate(fake.summary_requests):
        for term in absent:
            assert not contains(request_text(request), term), (
                f"summary request {i} contains {term!r}, which comes from an email that is not kept"
            )


def check_urgent_marked(emails, replies, summaries, kept, fake):
    """Changing whether any one kept email is classified urgent changes every
    summary request."""
    for email_id in kept:
        was_urgent = label("urgent") in replies[email_id]
        flipped = dict(replies, **{email_id: [label("normal" if was_urgent else "urgent")]})
        _, _, other = run_digest(emails, flipped, summaries)
        assert other.summary_requests, f"emails {kept} are kept, but the model got no summary request"
        for i, (a, b) in enumerate(zip(fake.summary_requests, other.summary_requests)):
            assert a != b, (
                f"summary request {i} did not change when email {email_id} was classified "
                f"{'normal' if was_urgent else 'urgent'} instead of {'urgent' if was_urgent else 'not urgent'}"
            )


def check_call_bound(lm, n_valid):
    """At most 2n + 2 model calls, where n is the number of accepted emails."""
    assert len(lm.calls) <= 2 * n_valid + 2, (
        f"{len(lm.calls)} model calls for {n_valid} accepted emails; the limit is {2 * n_valid + 2}"
    )


def check_emails_unchanged(emails, before):
    """The list and the emails in it are not modified."""
    assert emails == before, "write_digest changed the emails it was given"


def check_repeatable(emails, replies, summaries, lm, result):
    """Equal emails and equal replies give equal calls and an equal result."""
    second, again, _ = run_digest(copy.deepcopy(emails), replies, summaries)

    def calls(model):
        return sorted(json.dumps(c, sort_keys=True) for c in model.calls)

    assert calls(again) == calls(lm), "equal emails and replies should give equal model calls"
    assert second == result, "equal emails and replies should give an equal digest"


@pytest.mark.parametrize(
    "emails, replies, summaries, kept, n_valid, expected, absent",
    [
        pytest.param(*vary(), id="base"),
        pytest.param(*vary(emails=[], kept=[], n_valid=0, expected=None, absent=[]), id="empty"),
        pytest.param(*vary(emails=[URGENT], kept=[URGENT["id"]], n_valid=1, absent=[]), id="one_email"),
        pytest.param(*vary(emails=[URGENT, NORMAL, IGNORE, BLANK]), id="rejected_blank"),
        pytest.param(*vary(emails=[URGENT, NORMAL, IGNORE, None]), id="rejected_not_dict"),
        pytest.param(
            *vary(emails=[BLANK, make_email(7, "", ""), None], kept=[], n_valid=0, expected=None, absent=[]),
            id="all_rejected",
        ),
        pytest.param(
            *vary(
                replies={URGENT["id"]: [label("ignore")], NORMAL["id"]: [label("ignore")]},
                kept=[], expected=None, absent=["ZephyrToner", "cartridges", "Orlin", "Thursday"],
            ),
            id="all_ignore",
        ),
        pytest.param(*vary(replies={URGENT["id"]: [label("normal")]}), id="no_urgent"),
        pytest.param(*vary(replies={NORMAL["id"]: [NO_LABEL, label("normal")]}), id="retry_label"),
        # Both of classify's replies state no label: "unknown", kept like normal.
        pytest.param(*vary(replies={NORMAL["id"]: [NO_LABEL]}), id="unknown"),
        # An urgent email and a normal reply in one thread. The reply's subject
        # does not contain the first email's, so keeping only the latest email
        # of a thread drops it; and marking only the thread as urgent hides
        # whether the reply itself is classified urgent.
        pytest.param(
            *vary(
                emails=[URGENT, NORMAL, IGNORE, THREAD_REPLY], replies={THREAD_REPLY["id"]: [label("normal")]},
                kept=[URGENT["id"], NORMAL["id"], THREAD_REPLY["id"]], n_valid=4,
            ),
            id="thread_kept_pair",
        ),
        pytest.param(
            *vary(
                emails=[URGENT, NORMAL, IGNORE, THREAD_AD], replies={THREAD_AD["id"]: [label("ignore")]},
                n_valid=4, absent=["ZephyrToner", "cartridges", "Pennyroyal", "raffle"],
            ),
            id="thread_mixed_ignore",
        ),
        pytest.param(*vary(emails=[URGENT, dict(NORMAL, subject=""), IGNORE]), id="subject_blank"),
        pytest.param(
            *vary(emails=[URGENT, dict(NORMAL, subject="Budget {q3} up 50%"), IGNORE]), id="subject_format_chars"
        ),
        pytest.param(
            *vary(
                emails=[URGENT, *MANY, IGNORE], replies={e["id"]: [label("normal")] for e in MANY},
                kept=[URGENT["id"], *(e["id"] for e in MANY)], n_valid=22,
            ),
            id="many",
        ),
        # Double spaces: counting words with split(" ") would see more than the
        # limit. The second reply (one word per line) is not usable, so code
        # that wrongly retries must still return the first.
        pytest.param(
            *vary(summaries=[WORDS_AT_LIMIT, WORDS_OVER_LIMIT], expected=WORDS_AT_LIMIT), id="summary_max_words"
        ),
        # One word per line: counting words with split(" ") would see one word.
        pytest.param(*vary(summaries=[WORDS_OVER_LIMIT, SUMMARY], expected=None), id="summary_over_limit"),
        pytest.param(*vary(summaries=["", SUMMARY], expected=None), id="summary_empty"),
        pytest.param(*vary(summaries=["  \n ", SUMMARY], expected=None), id="summary_whitespace"),
        pytest.param(
            *vary(
                summaries=[raising(OutputTruncated("partial", model="scripted", max_tokens=100, output_tokens=100)), SUMMARY],
                expected=None,
            ),
            id="summary_truncated",
        ),
        # Not a RuntimeError, unlike every exception defined in llm.py.
        pytest.param(*vary(summaries=[raising(ConnectionError("network down")), SUMMARY], expected=None), id="summary_raises"),
        pytest.param(*vary(summaries=[WORDS_OVER_LIMIT], expected=None), id="summary_both_over"),
    ],
)
def test_write_digest(emails, replies, summaries, kept, n_valid, expected, absent):
    before = copy.deepcopy(emails)
    result, lm, fake = run_digest(emails, replies, summaries)

    check_result_text(result)
    check_result(result, expected)
    check_usable_rule(fake, result)
    check_summary_requested(fake, kept)
    check_subjects(fake, before, kept)
    check_not_kept_no_effect(before, replies, summaries, kept, fake)
    check_ignore_not_sent(fake, absent)
    check_urgent_marked(before, replies, summaries, kept, fake)
    check_call_bound(lm, n_valid)
    check_emails_unchanged(emails, before)
    check_repeatable(before, replies, summaries, lm, result)


# ------------------------------------------------------------------ live ---

_digests: dict = {}


def live_digests(archive, lm) -> list[tuple[dict, str]]:
    """(gold day, your digest) for each day in tests/fixtures/digest_days.json.
    Computed once and shared by the three live tests."""
    if "days" not in _digests:
        days = eval_slice(load_fixture("digest_days.json"))
        by_id = {email["id"]: email for email in archive}

        def run(day):
            return adapters.run_daily_digest([by_id[i] for i in day["email_ids"]], lm)

        with ThreadPoolExecutor(max_workers=5) as pool:
            _digests["days"] = list(zip(days, pool.map(run, days)))
    return _digests["days"]


def report(what: str, problems: list[str], n: int) -> None:
    print(f"digest {what}: {n - len({p.split(':')[0] for p in problems})} of {n} days pass")
    if problems:
        print("problems:\n" + "\n".join(problems))
    assert not problems, f"Digest {what} check failed:\n" + "\n".join(problems)


@pytest.mark.live
def test_live_length(archive, live_lm):
    """Each digest is non-empty and at most MAX_WORDS words, as the model
    wrote it."""
    days = live_digests(archive, live_lm)
    problems = []
    for day, digest in days:
        check_digest(digest, f"Day {day['date']}.")
        words = len(digest.split())
        if not digest.strip():
            problems.append(f"{day['date']}: the digest is empty")
        elif words > MAX_WORDS:
            problems.append(f"{day['date']}: {words} words; the limit is {MAX_WORDS} (len(digest.split()))")
    report("length", problems, len(days))


@pytest.mark.live
def test_live_mentions_every_urgent_item(archive, live_lm):
    """Each gold urgent email lists groups of aliases. The digest must
    contain at least one alias from every group."""
    days = live_digests(archive, live_lm)
    problems = []
    for day, digest in days:
        for item in day["urgent"]:
            for group in item["must_mention"]:
                if not contains_any(digest, group):
                    problems.append(
                        f"{day['date']}: urgent email {item['id']} is not covered; expected "
                        f"one of {group} in the digest.\n    digest: {digest!r}"
                    )
    report("must-mention", problems, len(days))


@pytest.mark.live
def test_live_mentions_nothing_from_ignore_pile(archive, live_lm):
    days = live_digests(archive, live_lm)
    problems = []
    for day, digest in days:
        for item in day["ignore"]:
            for term in item["must_not_mention"]:
                if contains(digest, term):
                    problems.append(
                        f"{day['date']}: the digest contains {term!r}, which comes from "
                        f"ignore email {item['id']}.\n    digest: {digest!r}"
                    )
    report("must-not-mention", problems, len(days))
