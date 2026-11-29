"""Tests for problem (priority)."""

from __future__ import annotations

import copy
from concurrent.futures import ThreadPoolExecutor

# pyrefly: ignore[missing-import]
import pytest

from cs329z_hw1.llm import ScriptedLM
from cs329z_hw1 import adapters
from cs329z_hw1.pipelines.priority import (
    NO_BODY,
    NO_RECIPIENTS,
    NO_SUBJECT,
    build_messages,
    validate_email,
)
from tests.conftest import eval_slice
from tests.helpers import load_fixture
from tests.thresholds import PRIORITY_MIN_ACCURACY

CATEGORIES = ("urgent", "normal", "ignore", "unknown")

EMAILS = [
    {
        "id": "em-90001",
        "thread_id": "th-90001",
        "reply_to": None,
        "from": "dana.ortiz@cardinal.example",
        "to": ["sam.lee@cardinal.example"],
        "date": "2001-05-14T15:02:00Z",
        "subject": "Need your sign-off on the Q2 forecast by 5pm today",
        "body": "Sam,\n\nFinance closes the book at 5pm. Please reply with your approval.\n\nDana",
    },
    {
        "id": "em-90002",
        "thread_id": "th-90002",
        "reply_to": None,
        "from": "deals@officesupplies.example",
        "to": ["sam.lee@cardinal.example"],
        "date": "2001-05-14T16:40:00Z",
        "subject": "",
        "body": "Here is our forecast\n\n ",
    },
]

# The scripted model replies with these whatever your prompt asks for. None
# of them is written in your format, except by coincidence. The replies in
# NO_LABEL contain no label word at all, so they must give "unknown"; the
# others may parse to a label or to "unknown", depending on the format your
# prompt asked for.
REPLIES = {
    "plain_word": "urgent",
    "upper_case": "IGNORE",
    "mixed_case_sentence": "I would say this one is Normal.",
    "two_categories": "This is either urgent or normal, it is hard to say.",
    "all_three": "urgent? normal? ignore? I cannot decide.",
    "garbage": "%%% <<>> lorem ipsum 12345 {]",
    "empty": "",
    "whitespace": "  \n\n\t ",
    "refusal": "I'm sorry, I can't help with that.",
    "json_wrong_label": '{"label": "high", "why": "deadline today"}',
    "json_like": '{"category": "urgent", "reason": "deadline today"}',
    "long_multiline": "Let me think.\n\n" + "The sender wants something. " * 80 + "\n\nFinal: normal",
}
NO_LABEL = {"garbage", "empty", "whitespace", "refusal", "json_wrong_label"}


def check_contract(result, reply: str) -> None:
    shown = f"The scripted model replied {reply[:80]!r}; run_priority returned {result!r}."
    assert isinstance(result, dict), f"run_priority should return a dict. {shown}"
    assert "category" in result and "reason" in result, (
        f"The result needs the keys 'category' and 'reason'. {shown}"
    )
    assert result["category"] in CATEGORIES, (
        f"'category' must be one of {CATEGORIES} (lower case) whatever the model replies. {shown}"
    )
    assert isinstance(result["reason"], str) and result["reason"].strip(), (
        f"'reason' must be a non-empty string whatever the model replies. {shown}"
    )


@pytest.mark.parametrize("name", list(REPLIES))
@pytest.mark.parametrize("email", EMAILS, ids=["with_subject", "blank_subject"])
def test_contract_holds_for_any_reply(name, email):
    """run_priority returns a valid result, and does not raise, for replies
    that follow no particular format."""
    reply = REPLIES[name]
    lm = ScriptedLM([reply], repeat_last=True)
    result = adapters.run_priority(email, lm)
    check_contract(result, reply)
    assert len(lm.calls) >= 1, "run_priority should call the model at least once; it made no calls."
    if name in NO_LABEL:
        assert result["category"] == "unknown", (
            f"The reply {reply[:60]!r} states no label, so category must be 'unknown', "
            f"not a guess; got {result['category']!r}."
        )


def test_email_is_not_modified():
    # pyrefly: ignore[bad-argument-type]
    email = dict(EMAILS[0], to=list(EMAILS[0]["to"]))
    # pyrefly: ignore[bad-argument-type]
    before = dict(email, to=list(email["to"]))
    # pyrefly: ignore[bad-argument-type]
    adapters.run_priority(email, ScriptedLM(["normal"], repeat_last=True))
    assert email == before, "run_priority should not change the email dict it is given."


# -------------------------------------------------------- validate_email ---
# Each case starts from a valid email and changes one thing, so a failure
# points at that one change.

VALID = EMAILS[0]
BLANK_SUBJECT = EMAILS[1]


def without(email, key):
    return {k: v for k, v in email.items() if k != key}


@pytest.mark.parametrize(
    "email",
    [
        VALID,
        BLANK_SUBJECT,  # the body alone is enough to classify
        dict(VALID, body="  \n "),  # the subject alone is enough too
        dict(VALID, subject="", body="x"),  # smallest non-blank content
        dict(VALID, to=[]),  # BCC or mailing-list mail
        dict(VALID, reply_to="em-00001"),
        dict(VALID, labels=["x"]),  # extra keys are ignored, not rejected
    ],
    ids=["full", "blank_subject", "blank_body", "one_char_body", "empty_to", "reply_to_str", "extra_key"],
)
def test_validate_accepts_classifiable_email(email):
    problem = validate_email(email)
    assert problem is None, f"validate_email rejected a classifiable email: {problem!r}"


@pytest.mark.parametrize(
    "email",
    [
        None,
        [],
        "an email",
        without(VALID, "body"),
        without(VALID, "from"),  # "from" is a keyword, so Email cannot declare it
        dict(VALID, subject=None),  # None is valid only for reply_to
        dict(VALID, reply_to=123),  # reply_to must be a str or None
        dict(VALID, to="sam.lee@cardinal.example"),
        dict(VALID, to=[None]),
        dict(VALID, subject="", body=""),
        dict(VALID, subject="  ", body="\n\t"),  # blank means empty after strip()
    ],
    ids=[
        "none", "list", "str", "missing_body", "missing_from",
        "subject_none", "reply_to_int", "to_str", "to_has_none", "both_empty", "both_whitespace",
    ],
)
def test_validate_rejects_with_reason(email):
    problem = validate_email(email)
    assert isinstance(problem, str) and problem.strip(), (
        f"validate_email should return a non-empty reason for {email!r}; got {problem!r}."
    )


def test_validate_does_not_modify_email():
    email = copy.deepcopy(VALID)
    validate_email(email)
    assert email == VALID, "validate_email should not change the email dict it is given."


# -------------------------------------------------------- build_messages ---
# Testing strategy
#
# partition on subject: "", only whitespace, non-blank
# partition on body: "", only whitespace, non-blank
#   (precondition: subject and body are not both blank)
# partition on to: length 0, length 1, length > 1
# partition on reply_to: None, "", non-empty str
# partition on extra keys: none, some
# partition on subject/body text: contains { } %, does not  (glass box)
#
# VALID covers one subdomain of every partition. Each other case changes one
# thing from VALID to cover one more subdomain, so a failure points at that
# one change. test_build_messages checks the whole contract for each case,
# one helper per clause.

LABELS = ("urgent", "normal", "ignore")


def check_shape(messages):
    """[system, user], each with exactly role and non-blank str content.
    Returns the system and user contents."""
    assert isinstance(messages, list) and len(messages) == 2, f"expected [system, user], got {messages!r}"
    for message, role in zip(messages, ("system", "user")):
        assert isinstance(message, dict) and set(message) == {"role", "content"}, f"bad message {message!r}"
        assert message["role"] == role, f"expected role {role!r}, got {message['role']!r}"
        assert isinstance(message["content"], str) and message["content"].strip(), f"blank {role} content"
    return messages[0]["content"], messages[1]["content"]


def check_system(system):
    """Names the labels, asks for JSON with category and reason, and is the
    same for every email."""
    for label in LABELS:
        assert label in system, f"system message should name the label {label!r}"
    assert "json" in system.lower(), "system message should ask for a JSON reply"
    assert "category" in system and "reason" in system, "system message should name the keys category and reason"
    assert system == build_messages(VALID)[0]["content"], "system message should not depend on the email"


def check_user_contains_email(user, email):
    """from, date, every recipient, subject and body unchanged, or the
    placeholder for an empty to or a blank subject or body."""
    assert email["from"] in user and email["date"] in user, "user message should contain from and date unchanged"
    if email["to"]:
        for address in email["to"]:
            assert address in user, f"user message should contain recipient {address!r}"
    else:
        assert NO_RECIPIENTS.strip() and NO_RECIPIENTS in user, "user message should contain NO_RECIPIENTS"
    for field, placeholder in (("subject", NO_SUBJECT), ("body", NO_BODY)):
        if email[field].strip():
            assert email[field] in user, f"user message should contain {field} unchanged and in full"
        else:
            assert placeholder.strip() and placeholder in user, f"user message should contain the {field} placeholder"


def check_reply_status_matters(email, user):
    """Flipping reply_to between None and a str changes the user message."""
    flipped = dict(email, reply_to="em-00001" if email["reply_to"] is None else None)
    assert build_messages(flipped)[1]["content"] != user, "reply_to None vs str should change the user message"


def check_ignored_fields(email, messages):
    """id, thread_id, the value of a str reply_to and extra keys do not
    change the output."""
    ignored = [dict(email, id="em-99999"), dict(email, thread_id="th-99999"), dict(email, x_extra=["x"])]
    if email["reply_to"] is not None:
        ignored.append(dict(email, reply_to=email["reply_to"] + "-other"))
    for variant in ignored:
        assert build_messages(variant) == messages, "ignored fields should not change the output"


def check_deterministic(email, messages):
    """An equal email gives equal messages, in new objects."""
    again = build_messages(copy.deepcopy(email))
    assert again == messages, "build_messages should be deterministic"
    assert again is not messages and all(a is not b for a, b in zip(again, messages)), "each call should return new objects"


@pytest.mark.parametrize(
    "email",
    [
        VALID,  # subject and body non-blank, one recipient, reply_to None, no extra keys
        dict(VALID, subject=""),
        dict(VALID, subject=" \t\n"),
        dict(VALID, subject="Forecast {0} due at 5pm, 100% {required}"),
        dict(VALID, body=""),
        dict(VALID, body="  \n "),
        dict(VALID, body="Totals: {category} at 50% of {}.\n\nPlease review."),
        dict(VALID, to=[]),
        dict(VALID, to=["sam.lee@cardinal.example", "kim.wu@cardinal.example", "ops@cardinal.example"]),
        dict(VALID, reply_to=""),
        dict(VALID, reply_to="em-00001"),
        dict(VALID, labels=["work"]),
    ],
    ids=[
        "full",
        "subject_empty",
        "subject_whitespace",
        "subject_format_chars",
        "body_empty",
        "body_whitespace",
        "body_format_chars",
        "to_empty",
        "to_many",
        "reply_to_empty_str",
        "reply_to_str",
        "extra_key",
    ],
)
def test_build_messages(email):
    assert validate_email(email) is None, "test case must satisfy the precondition"
    before = copy.deepcopy(email)

    messages = build_messages(email)

    assert email == before, "build_messages should not change the email dict it is given."
    system, user = check_shape(messages)
    check_system(system)
    check_user_contains_email(user, email)
    check_reply_status_matters(email, user)
    check_ignored_fields(email, messages)
    check_deterministic(email, messages)


# ------------------------------------------------------------------ live ---


@pytest.mark.live
def test_live_accuracy(live_lm):
    """Agreement with the gold labels in tests/fixtures/priority_gold.json."""
    gold = eval_slice(load_fixture("priority_gold.json"))
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(lambda item: adapters.run_priority(item["email"], live_lm), gold))

    wrong = []
    unknown = []
    for item, result in zip(gold, results):
        check_contract(result, "(live model)")
        if result["category"] == "unknown":
            unknown.append(item["email"]["id"])
        if result["category"] != item["category"]:
            wrong.append(
                f"  {item['email']['id']} gold={item['category']} yours={result['category']} "
                f"subject={item['email']['subject'][:50]!r}"
            )
    correct = len(gold) - len(wrong)
    print(f"priority accuracy: {correct} of {len(gold)} (run with -s to see this when the test passes)")
    if wrong:
        print("disagreements:\n" + "\n".join(wrong))
    assert not unknown, (
        f"run_priority returned 'unknown' for {len(unknown)} of {len(gold)} emails: {unknown}. "
        "With the real model every reply should state a label; check your prompt and parser."
    )
    assert correct / len(gold) >= PRIORITY_MIN_ACCURACY, (
        f"{correct} of {len(gold)} emails match the gold label "
        f"({correct / len(gold):.0%}); at least {PRIORITY_MIN_ACCURACY:.0%} is required. "
        "Disagreements:\n" + "\n".join(wrong)
    )
