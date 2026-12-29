"""Verified synthetic records for summary repair and Python generation.

The records intentionally use only plain dictionaries so they can be exported
to JSONL or adapted to any trainer without coupling this module to a training
framework.  Generation is deterministic, split families never overlap, and a
record is returned only after its gold answer has passed mechanical checks.
"""

from __future__ import annotations

from copy import deepcopy
import hashlib
import random
import re
from typing import Any, Callable, Mapping

from app.contracts import extract_answer_contract
from app.io import Task
from app.strategy import _summary_repair_task
from app.validators import ValidationStatus, validate_answer


Record = dict[str, Any]
CodeBuilder = Callable[[random.Random], tuple[str, str, str, list[str], list[dict[str, Any]]]]

DEFAULT_COUNTS: dict[str, dict[str, int]] = {
    "train": {"summary": 64, "code": 96},
    "dev": {"summary": 16, "code": 32},
    "cal": {"summary": 16, "code": 32},
}

_SPLITS = ("train", "dev", "cal")
_SUMMARY_FAMILIES: dict[str, tuple[str, ...]] = {
    "train": (
        "two_sentence_tradeoff",
        "three_bullet_response_max10",
        "four_step_numbered_max6",
        "two_sentence_exact18",
    ),
    "dev": (
        "three_sentence_problem_response",
        "two_bullet_contrast_max8",
        "three_step_numbered_max5",
        "one_sentence_exact14",
    ),
    "cal": (
        "two_sentence_max16",
        "four_bullet_coverage_max7",
        "two_step_numbered_exact3",
        "three_sentence_exact18",
    ),
}
_SYSTEM_SUMMARY = (
    "Preserve the important meaning and obey every exact sentence, bullet, and word constraint."
)
_SYSTEM_CODE = (
    "Return one minimal executable implementation only. Preserve the requested signature "
    "and implement every stated edge case exactly. Do not invent type checks, exceptions, "
    "restrictions, docstrings, or commentary. Before answering, verify the code against each "
    "explicit requirement in the prompt, especially inclusive/exclusive boundaries, "
    "adjacency, tie-breaks, duplicates, and empty inputs."
)
_CODE_OPENERS = (
    "Implement",
    "Write",
    "Define",
    "Create",
    "Provide an implementation of",
    "Produce",
    "Develop",
    "Construct",
    "Build",
    "Supply",
    "Code",
    "Return an implementation of",
)


# Every item is deliberately one lexical word.  That lets the exact-word family
# vary its content without accidentally changing its 18-word surface contract.
_SUMMARY_SLOTS: tuple[tuple[str, str, str, str, str, str], ...] = (
    ("Transit", "access", "mobility", "funding", "capacity", "grants"),
    ("Solar", "savings", "resilience", "cost", "space", "rebates"),
    ("Cycling", "health", "access", "safety", "weather", "lanes"),
    ("Tutoring", "literacy", "confidence", "staffing", "scheduling", "training"),
    ("Recycling", "reuse", "savings", "sorting", "contamination", "labels"),
    ("Telehealth", "access", "speed", "privacy", "bandwidth", "encryption"),
    ("Libraries", "literacy", "access", "funding", "staffing", "partnerships"),
    ("Wetlands", "drainage", "habitat", "space", "maintenance", "restoration"),
    ("Robotics", "precision", "safety", "cost", "training", "pilots"),
    ("Composting", "reuse", "savings", "odors", "sorting", "education"),
    ("Mentoring", "confidence", "retention", "staffing", "matching", "outreach"),
    ("Batteries", "resilience", "savings", "cost", "recycling", "subsidies"),
    ("Clinics", "access", "health", "staffing", "capacity", "hiring"),
    ("Sensors", "safety", "efficiency", "privacy", "maintenance", "audits"),
    ("Gardens", "health", "community", "space", "watering", "volunteers"),
    ("Insulation", "comfort", "savings", "cost", "disruption", "rebates"),
    ("Carpools", "mobility", "savings", "scheduling", "capacity", "matching"),
    ("Workshops", "skills", "confidence", "staffing", "attendance", "outreach"),
    ("Reservoirs", "supply", "resilience", "cost", "evaporation", "monitoring"),
    ("Archives", "access", "preservation", "funding", "formatting", "digitization"),
    ("Playgrounds", "health", "community", "safety", "maintenance", "inspections"),
    ("Ferries", "mobility", "access", "weather", "capacity", "scheduling"),
    ("Orchards", "habitat", "produce", "watering", "pests", "training"),
    ("Heatpumps", "comfort", "savings", "cost", "installation", "rebates"),
)

_ACTION_SLOTS: tuple[tuple[str, str, str, str], ...] = (
    ("pumps", "pressure", "leaks", "report"),
    ("valves", "temperature", "damage", "log"),
    ("cables", "voltage", "faults", "checklist"),
    ("filters", "flow", "blockages", "record"),
    ("alarms", "status", "failures", "ticket"),
    ("batteries", "charge", "swelling", "worksheet"),
    ("doors", "alignment", "cracks", "form"),
    ("sensors", "accuracy", "drift", "summary"),
    ("motors", "speed", "noise", "report"),
    ("lights", "brightness", "flicker", "log"),
    ("hoses", "pressure", "wear", "checklist"),
    ("meters", "readings", "errors", "record"),
    ("panels", "output", "damage", "ticket"),
    ("routers", "latency", "outages", "worksheet"),
    ("locks", "status", "tampering", "form"),
    ("vents", "airflow", "dust", "summary"),
    ("boilers", "temperature", "leaks", "report"),
    ("ladders", "stability", "damage", "log"),
    ("cranes", "load", "faults", "checklist"),
    ("freezers", "temperature", "thawing", "record"),
    ("sprinklers", "pressure", "blockages", "ticket"),
    ("cameras", "focus", "failures", "worksheet"),
    ("elevators", "speed", "noise", "form"),
    ("generators", "voltage", "wear", "summary"),
)


def _rng(seed: int, *parts: object) -> random.Random:
    material = ":".join((str(seed), *(str(part) for part in parts))).encode("utf-8")
    digest = hashlib.sha256(material).digest()
    return random.Random(int.from_bytes(digest[:16], "big"))


def _checks(report: Any) -> list[dict[str, str]]:
    return [
        {
            "name": check.name,
            "status": check.status.value,
            "expected": check.expected,
            "actual": check.actual,
        }
        for check in report.checks
    ]


def _assert_atoms(text: str, atoms: list[str], *, field: str) -> None:
    folded = text.casefold()
    missing = [atom for atom in atoms if atom.casefold() not in folded]
    if missing:
        raise AssertionError(f"{field} is missing semantic atoms: {missing}")


def _summary_payload(
    split: str,
    kind: str,
    index: int,
    seed: int,
) -> tuple[str, str, str, list[str]]:
    # Allocate the 24 cards as 16 train / 4 dev / 4 calibration cards after a
    # seeded family-specific shuffle.  At the default counts, this guarantees
    # that no source/draft/gold conversation is duplicated across splits.
    occurrence = index // len(_SUMMARY_FAMILIES[split])
    split_start = {"train": 0, "dev": 16, "cal": 20}[split]
    summary_order = list(range(len(_SUMMARY_SLOTS)))
    _rng(seed, "summary-order", kind).shuffle(summary_order)
    slot_index = summary_order[(split_start + occurrence) % len(summary_order)]
    subject, benefit_a, benefit_b, challenge_a, challenge_b, response = _SUMMARY_SLOTS[
        slot_index
    ]

    if kind == "two_sentence_tradeoff":
        source = (
            f"{subject} programs improve {benefit_a}. Planners warn that "
            f"{challenge_a} can limit reliable adoption."
        )
        contract = "Summarize the passage in exactly two sentences."
        gold = (
            f"{subject} programs improve {benefit_a}. "
            f"However, {challenge_a} can limit reliable adoption."
        )
        failed = (
            f"{subject} programs improve {benefit_a}, although {challenge_a} "
            "can limit reliable adoption."
        )
        atoms = [subject, benefit_a, challenge_a]
    elif kind == "three_bullet_response_max10":
        source = (
            f"The {subject} program expands {benefit_a}. Its main constraint is "
            f"{challenge_a}. Leaders respond through {response}."
        )
        contract = "Summarize the passage in exactly three bullet points, each at most 10 words."
        gold = (
            f"- {subject} expands {benefit_a}.\n"
            f"- Main constraint: {challenge_a}.\n"
            f"- Leaders respond through {response}."
        )
        failed = (
            f"{subject} expands {benefit_a}. The main constraint is {challenge_a}. "
            f"Leaders respond through {response}."
        )
        atoms = [subject, benefit_a, challenge_a, response]
    elif kind == "four_step_numbered_max6":
        action_order = list(range(len(_ACTION_SLOTS)))
        _rng(seed, "summary-action-order", kind).shuffle(action_order)
        action_index = action_order[(split_start + occurrence) % len(action_order)]
        object_name, metric, incident, document = _ACTION_SLOTS[action_index]
        source = (
            f"Technicians must inspect {object_name}, record {metric}, report "
            f"{incident}, and archive the {document}."
        )
        contract = "Summarize the passage in exactly four numbered items, each at most 6 words."
        gold = (
            f"1. Inspect {object_name}.\n"
            f"2. Record {metric}.\n"
            f"3. Report {incident}.\n"
            f"4. Archive the {document}."
        )
        failed = (
            f"- Inspect {object_name}.\n"
            f"- Record {metric}.\n"
            f"- Report {incident}.\n"
            f"- Archive the {document}."
        )
        atoms = [object_name, metric, incident, document]
    elif kind == "two_sentence_exact18":
        source = (
            f"{subject} programs improve {benefit_a} and {benefit_b}. Yet "
            f"{challenge_a} and {challenge_b} constrain adoption in many communities."
        )
        contract = "Summarize the passage in exactly two sentences and exactly 18 words."
        gold = (
            f"{subject} programs improve {benefit_a} and {benefit_b}. However, "
            f"{challenge_a} and {challenge_b} still constrain broad adoption across "
            "many communities today."
        )
        failed = gold + " Overall."
        atoms = [subject, benefit_a, benefit_b, challenge_a, challenge_b]
    elif kind == "three_sentence_problem_response":
        source = (
            f"{subject} programs improve {benefit_a}. {challenge_a} can limit "
            f"adoption. Leaders respond through {response}."
        )
        contract = "Summarize the passage in exactly three sentences."
        gold = (
            f"{subject} programs improve {benefit_a}. {challenge_a} can limit "
            f"adoption. Leaders respond through {response}."
        )
        failed = (
            f"{subject} programs improve {benefit_a}. {challenge_a} can limit "
            f"adoption while leaders respond through {response}."
        )
        atoms = [subject, benefit_a, challenge_a, response]
    elif kind == "two_bullet_contrast_max8":
        source = (
            f"The {subject} program improves {benefit_a}, although {challenge_a} "
            "still limits adoption."
        )
        contract = "Summarize the passage in exactly two bullet points, each at most 8 words."
        gold = f"- {subject} improves {benefit_a}.\n- {challenge_a} still limits adoption."
        failed = f"{subject} improves {benefit_a}, but {challenge_a} still limits adoption."
        atoms = [subject, benefit_a, challenge_a]
    elif kind == "three_step_numbered_max5":
        action_order = list(range(len(_ACTION_SLOTS)))
        _rng(seed, "summary-action-order", kind).shuffle(action_order)
        object_name, metric, incident, _ = _ACTION_SLOTS[
            action_order[(split_start + occurrence) % len(action_order)]
        ]
        source = (
            f"Technicians inspect {object_name}, record {metric}, and report {incident}."
        )
        contract = "Summarize the passage in exactly three numbered items, each at most 5 words."
        gold = (
            f"1. Inspect {object_name}.\n2. Record {metric}.\n3. Report {incident}."
        )
        failed = f"- Inspect {object_name}.\n- Record {metric}.\n- Report {incident}."
        atoms = [object_name, metric, incident]
    elif kind == "one_sentence_exact14":
        source = (
            f"{subject} improves {benefit_a}. {challenge_a} limits adoption, and "
            f"leaders offer {response}."
        )
        contract = "Summarize the passage in exactly one sentence and exactly 14 words."
        gold = (
            f"{subject} improves {benefit_a}, but {challenge_a} still limits adoption "
            f"despite new {response} support efforts today."
        )
        failed = gold + " Overall."
        atoms = [subject, benefit_a, challenge_a, response]
    elif kind == "two_sentence_max16":
        source = (
            f"{subject} programs improve {benefit_a}, but {challenge_a} still limits adoption."
        )
        contract = "Summarize the passage in exactly two sentences and at most 16 words."
        gold = f"{subject} improves {benefit_a}. {challenge_a} still limits adoption."
        failed = f"{subject} improves {benefit_a}, but {challenge_a} still limits adoption."
        atoms = [subject, benefit_a, challenge_a]
    elif kind == "four_bullet_coverage_max7":
        source = (
            f"{subject} supports {benefit_a} and {benefit_b}. Its main challenge is "
            f"{challenge_a}. Leaders respond through {response}."
        )
        contract = "Summarize the passage in exactly four bullet points, each at most 7 words."
        gold = (
            f"- {subject} supports {benefit_a}.\n"
            f"- It also improves {benefit_b}.\n"
            f"- Challenge: {challenge_a}.\n"
            f"- Response: {response}."
        )
        failed = (
            f"{subject} supports {benefit_a} and {benefit_b}. {challenge_a} is the "
            f"challenge, answered through {response}."
        )
        atoms = [subject, benefit_a, benefit_b, challenge_a, response]
    elif kind == "two_step_numbered_exact3":
        action_order = list(range(len(_ACTION_SLOTS)))
        _rng(seed, "summary-action-order", kind).shuffle(action_order)
        object_name, metric, _, _ = _ACTION_SLOTS[
            action_order[(split_start + occurrence) % len(action_order)]
        ]
        source = f"Technicians carefully inspect {object_name} and promptly record {metric}."
        contract = "Summarize the passage in exactly two numbered items, each in exactly 3 words."
        gold = f"1. Inspect {object_name} carefully.\n2. Record {metric} promptly."
        failed = f"- Inspect {object_name} carefully.\n- Record {metric} promptly."
        atoms = [object_name, metric]
    elif kind == "three_sentence_exact18":
        source = (
            f"{subject} improves {benefit_a}. {challenge_a} and {challenge_b} "
            f"constrain adoption. Leaders offer {response}."
        )
        contract = "Summarize the passage in exactly three sentences and exactly 18 words."
        gold = (
            f"{subject} improves {benefit_a}. {challenge_a} and {challenge_b} constrain "
            f"adoption. Leaders answer with targeted {response} support across local "
            "communities today."
        )
        failed = gold + " Overall."
        atoms = [subject, benefit_a, challenge_a, challenge_b, response]
    else:  # pragma: no cover - private callers use the closed tuple above
        raise ValueError(f"unsupported summary kind: {kind}")
    return source, contract, failed, atoms + [gold]


def _summary_record(split: str, kind: str, index: int, seed: int) -> Record:
    source, contract_text, failed, atoms_and_gold = _summary_payload(
        split, kind, index, seed
    )
    atoms, gold = atoms_and_gold[:-1], atoms_and_gold[-1]
    contract = extract_answer_contract(contract_text)
    draft_report = validate_answer(failed, contract)
    gold_report = validate_answer(gold, contract)
    if contract.issues:
        raise AssertionError(f"generated contract is not fully understood: {contract.issues}")
    if draft_report.status is not ValidationStatus.FAIL:
        raise AssertionError("generated failed draft unexpectedly passes its contract")
    if gold_report.status is not ValidationStatus.PASS:
        raise AssertionError(f"generated gold fails its contract: {gold_report.failures}")
    for field, text in (("source", source), ("failed draft", failed), ("gold", gold)):
        _assert_atoms(text, atoms, field=field)

    base_prompt = f"{contract_text}\n\n'{source}'"
    user = _summary_repair_task(
        Task(f"ft-summary-{split}-{kind}-{index:04d}", base_prompt),
        failed,
    ).prompt
    return {
        "id": f"ft-summary-{split}-{kind}-{index:04d}",
        "category": "summary_repair",
        "family": f"summary_{kind}",
        "split": split,
        "messages": [
            {"role": "system", "content": _SYSTEM_SUMMARY},
            {"role": "user", "content": user},
            {"role": "assistant", "content": gold},
        ],
        "verification": {
            "kind": "summary_repair",
            "contract_text": contract_text,
            "structure_signature": kind,
            "template_signature": f"summary:{kind}",
            "base_prompt": base_prompt,
            "semantic_atoms": atoms,
            "source": source,
            "failed_draft": failed,
            "failed_draft_status": draft_report.status.value,
            "gold_status": gold_report.status.value,
            "gold_checks": _checks(gold_report),
            "mechanically_verified": True,
        },
    }


def _test(args: list[Any], expected: Any, kwargs: Mapping[str, Any] | None = None) -> dict[str, Any]:
    return {"args": args, "kwargs": dict(kwargs or {}), "expected": expected}


def _alternate_merge(rng: random.Random) -> tuple[str, str, str, list[str], list[dict[str, Any]]]:
    left = [rng.randrange(20) for _ in range(rng.randint(2, 5))]
    right = [rng.randrange(20) for _ in range(rng.randint(1, 4))]
    expected = []
    for index in range(max(len(left), len(right))):
        if index < len(left):
            expected.append(left[index])
        if index < len(right):
            expected.append(right[index])
    gold = (
        "def alternate_merge(left, right):\n"
        "    result = []\n"
        "    for index in range(max(len(left), len(right))):\n"
        "        if index < len(left):\n"
        "            result.append(left[index])\n"
        "        if index < len(right):\n"
        "            result.append(right[index])\n"
        "    return result"
    )
    return (
        "alternate_merge(left, right)",
        "Alternate items from left and right, then append leftovers in order.",
        gold,
        ["either input may be empty", "preserve order", "do not truncate the longer input"],
        [_test([left, right], expected), _test([[], [1, 2]], [1, 2]), _test([[1, 2], []], [1, 2])],
    )


def _prefix_totals(rng: random.Random) -> tuple[str, str, str, list[str], list[dict[str, Any]]]:
    values = [rng.randint(-8, 12) for _ in range(rng.randint(3, 7))]
    running = 0
    expected = []
    for value in values:
        running += value
        expected.append(running)
    gold = (
        "def prefix_totals(values):\n"
        "    result = []\n"
        "    total = 0\n"
        "    for value in values:\n"
        "        total += value\n"
        "        result.append(total)\n"
        "    return result"
    )
    return (
        "prefix_totals(values)",
        "Return cumulative totals after each input value.",
        gold,
        ["empty input returns []", "negative values are valid", "preserve input length"],
        [_test([values], expected), _test([[]], []), _test([[3, -1, 4]], [3, 2, 6])],
    )


def _second_largest(rng: random.Random) -> tuple[str, str, str, list[str], list[dict[str, Any]]]:
    unique = rng.sample(range(-20, 30), 4)
    values = unique + [unique[0], unique[2]]
    rng.shuffle(values)
    expected = sorted(set(values))[-2]
    return (
        "second_largest(nums)",
        "Return the second-largest distinct value.",
        "def second_largest(nums):\n    return sorted(set(nums))[-2]",
        ["duplicates count once", "negative values are valid", "assume two distinct values"],
        [_test([values], expected), _test([[-5, -1, -3]], -3), _test([[7, 7, 4, 4]], 4)],
    )


def _transition_count(rng: random.Random) -> tuple[str, str, str, list[str], list[dict[str, Any]]]:
    values = [rng.randrange(4) for _ in range(rng.randint(4, 9))]
    expected = sum(left != right for left, right in zip(values, values[1:]))
    return (
        "transition_count(values)",
        "Count adjacent positions where the value changes.",
        "def transition_count(values):\n    return sum(a != b for a, b in zip(values, values[1:]))",
        ["empty and one-item inputs return 0", "compare adjacent items only", "repeated runs count once per boundary"],
        [_test([values], expected), _test([[]], 0), _test([[1, 1, 2, 2, 1]], 2)],
    )


def _chunks(rng: random.Random) -> tuple[str, str, str, list[str], list[dict[str, Any]]]:
    values = list(range(rng.randint(5, 12)))
    size = rng.randint(2, 5)
    expected = [values[i : i + size] for i in range(0, len(values), size)]
    gold = "def chunked(values, size):\n    return [values[i:i + size] for i in range(0, len(values), size)]"
    return (
        "chunked(values, size)",
        "Split values into consecutive new lists of at most size elements.",
        gold,
        ["assume size is positive", "keep a shorter final chunk", "empty input returns []"],
        [_test([values, size], expected), _test([[], size], []), _test([[1, 2, 3], 1], [[1], [2], [3]])],
    )


def _word_counts(rng: random.Random) -> tuple[str, str, str, list[str], list[dict[str, Any]]]:
    words = [rng.choice(("red", "blue", "green")) for _ in range(8)]
    expected = {word: words.count(word) for word in dict.fromkeys(words)}
    gold = (
        "def word_counts(words):\n"
        "    counts = {}\n"
        "    for word in words:\n"
        "        counts[word] = counts.get(word, 0) + 1\n"
        "    return counts"
    )
    return (
        "word_counts(words)",
        "Return a dictionary mapping each exact word to its frequency.",
        gold,
        ["empty input returns {}", "matching is case-sensitive", "preserve exact keys"],
        [_test([words], expected), _test([[]], {}), _test([["A", "a", "A"]], {"A": 2, "a": 1})],
    )


def _merge_ranges(rng: random.Random) -> tuple[str, str, str, list[str], list[dict[str, Any]]]:
    start = rng.randint(-30, 20)
    first_end = start + rng.randint(2, 5)
    gap = first_end + rng.randint(2, 8)
    ranges = [
        [start, start + 1],
        [start + 2, first_end],
        [gap, gap + 1],
        [gap + 1, gap + rng.randint(3, 6)],
    ]
    expected = [[start, first_end], [gap, ranges[-1][1]]]
    gold = (
        "def merge_integer_ranges(ranges):\n"
        "    merged = []\n"
        "    for start, end in sorted(ranges):\n"
        "        if not merged or start > merged[-1][1] + 1:\n"
        "            merged.append([start, end])\n"
        "        else:\n"
        "            merged[-1][1] = max(merged[-1][1], end)\n"
        "    return merged"
    )
    return (
        "merge_integer_ranges(ranges)",
        "Merge inclusive integer intervals that overlap or touch at adjacent integers.",
        gold,
        ["empty input returns []", "input may be unsorted", "adjacent [1,2] and [3,4] merge"],
        [_test([[]], []), _test([ranges], expected), _test([[[5, 7], [1, 2]]], [[1, 2], [5, 7]])],
    )


def _longest_word(rng: random.Random) -> tuple[str, str, str, list[str], list[dict[str, Any]]]:
    tied_a, tied_b = rng.choice(
        (("alpha", "bravo"), ("table", "chair"), ("stone", "river"), ("amber", "cedar"))
    )
    short = rng.choice(("x", "go", "sun", "rain"))
    words = [short, tied_a, "to", tied_b]
    return (
        "longest_word(words)",
        "Return the longest string, breaking length ties by first appearance.",
        "def longest_word(words):\n    return max(words, key=len)",
        ["assume words is non-empty", "the first tied value wins", "do not sort"],
        [_test([words], tied_a), _test([["z"]], "z"), _test([["aa", "b", "cc"]], "aa")],
    )


def _flatten(rng: random.Random) -> tuple[str, str, str, list[str], list[dict[str, Any]]]:
    nested = [[rng.randrange(10) for _ in range(rng.randint(0, 3))] for _ in range(4)]
    expected = [item for group in nested for item in group]
    return (
        "flatten_once(groups)",
        "Flatten exactly one level of nested lists into a new list.",
        "def flatten_once(groups):\n    return [item for group in groups for item in group]",
        ["empty outer or inner lists are valid", "flatten only one level", "preserve order"],
        [_test([nested], expected), _test([[]], []), _test([[[], [1], [], [2, 3]]], [1, 2, 3])],
    )


def _transpose(rng: random.Random) -> tuple[str, str, str, list[str], list[dict[str, Any]]]:
    rows, cols = rng.randint(2, 4), rng.randint(2, 4)
    matrix = [[r * cols + c for c in range(cols)] for r in range(rows)]
    expected = [list(column) for column in zip(*matrix)]
    return (
        "transpose(matrix)",
        "Return the transpose of a rectangular matrix as lists.",
        "def transpose(matrix):\n    return [list(column) for column in zip(*matrix)] if matrix else []",
        ["empty matrix returns []", "rows may differ from columns", "do not mutate matrix"],
        [_test([matrix], expected), _test([[]], []), _test([[[1, 2, 3]]], [[1], [2], [3]])],
    )


def _run_lengths(rng: random.Random) -> tuple[str, str, str, list[str], list[dict[str, Any]]]:
    a, b = rng.sample(range(10), 2)
    values = [a, a, b, b, b, a]
    gold = (
        "def run_lengths(values):\n"
        "    result = []\n"
        "    for value in values:\n"
        "        if result and result[-1][0] == value:\n"
        "            result[-1][1] += 1\n"
        "        else:\n"
        "            result.append([value, 1])\n"
        "    return result"
    )
    return (
        "run_lengths(values)",
        "Encode consecutive runs as [value, count] lists.",
        gold,
        ["empty input returns []", "separated equal values form separate runs", "preserve order"],
        [_test([values], [[a, 2], [b, 3], [a, 1]]), _test([[]], []), _test([[4]], [[4, 1]])],
    )


def _partition(rng: random.Random) -> tuple[str, str, str, list[str], list[dict[str, Any]]]:
    values = [rng.randint(-10, 10) for _ in range(8)]
    expected = [[value for value in values if value % 2 == 0], [value for value in values if value % 2]]
    return (
        "partition_even_odd(values)",
        "Return [evens, odds], preserving the original order within both lists.",
        "def partition_even_odd(values):\n    return [[x for x in values if x % 2 == 0], [x for x in values if x % 2]]",
        ["zero is even", "negative integers are valid", "empty input gives [[], []]"],
        [_test([values], expected), _test([[]], [[], []]), _test([[0, -3, -2]], [[0, -2], [-3]])],
    )


def _indices_by_value(rng: random.Random) -> tuple[str, str, str, list[str], list[dict[str, Any]]]:
    values = [rng.randrange(4) for _ in range(8)]
    expected: dict[int, list[int]] = {}
    for index, value in enumerate(values):
        expected.setdefault(value, []).append(index)
    gold = (
        "def indices_by_value(values):\n"
        "    result = {}\n"
        "    for index in range(len(values)):\n"
        "        value = values[index]\n"
        "        result.setdefault(value, []).append(index)\n"
        "    return result"
    )
    return (
        "indices_by_value(values)",
        "Map each distinct value to the list of positions where it appears.",
        gold,
        ["empty input returns {}", "indices are zero-based", "position lists stay ascending"],
        [_test([values], expected), _test([[]], {}), _test([["a", "b", "a"]], {"a": [0, 2], "b": [1]})],
    )


def _window_sums(rng: random.Random) -> tuple[str, str, str, list[str], list[dict[str, Any]]]:
    values = [rng.randint(-5, 9) for _ in range(7)]
    size = rng.randint(2, 4)
    expected = [sum(values[i : i + size]) for i in range(len(values) - size + 1)]
    return (
        "window_sums(values, size)",
        "Return sums of every consecutive window of exactly size values.",
        "def window_sums(values, size):\n    return [sum(values[i:i + size]) for i in range(len(values) - size + 1)]",
        ["assume size is positive", "size larger than input returns []", "include the final full window"],
        [_test([values, size], expected), _test([[1, 2], 3], []), _test([[1, 2, 3], 1], [1, 2, 3])],
    )


def _invert_multimap(rng: random.Random) -> tuple[str, str, str, list[str], list[dict[str, Any]]]:
    marker = f"key{rng.randrange(1000, 9999)}"
    mapping = {"a": [1, 2], marker: [2, 3]}
    expected = {1: ["a"], 2: ["a", marker], 3: [marker]}
    gold = (
        "def invert_multimap(mapping):\n"
        "    result = {}\n"
        "    for key, values in mapping.items():\n"
        "        for value in values:\n"
        "            result.setdefault(value, []).append(key)\n"
        "    return result"
    )
    return (
        "invert_multimap(mapping)",
        "Invert a dictionary of key-to-list values into value-to-list keys, preserving iteration order.",
        gold,
        ["empty mapping returns {}", "a value may belong to multiple keys", "retain key iteration order"],
        [_test([mapping], expected), _test([{}], {}), _test([{"q": []}], {})],
    )


def _common_sorted(rng: random.Random) -> tuple[str, str, str, list[str], list[dict[str, Any]]]:
    left = [rng.randrange(8) for _ in range(7)]
    right = [rng.randrange(8) for _ in range(7)]
    expected = sorted(set(left) & set(right))
    return (
        "common_sorted(left, right)",
        "Return distinct values present in both inputs, sorted ascending.",
        "def common_sorted(left, right):\n    return sorted(set(left) & set(right))",
        ["duplicates appear once", "empty input produces []", "numeric ascending order"],
        [_test([left, right], expected), _test([[], [1]], []), _test([[3, 1, 3], [3, 2, 1]], [1, 3])],
    )


_CODE_BUILDERS: dict[str, tuple[tuple[str, CodeBuilder], ...]] = {
    "train": (
        ("alternating_merge", _alternate_merge),
        ("prefix_totals", _prefix_totals),
        ("second_largest_distinct", _second_largest),
        ("adjacent_transition_count", _transition_count),
        ("positive_chunks", _chunks),
        ("exact_word_counts", _word_counts),
        ("adjacent_integer_ranges", _merge_ranges),
        ("first_tie_longest", _longest_word),
    ),
    "dev": (
        ("flatten_one_level", _flatten),
        ("rectangular_transpose", _transpose),
        ("consecutive_run_lengths", _run_lengths),
        ("stable_parity_partition", _partition),
    ),
    "cal": (
        ("value_position_index", _indices_by_value),
        ("complete_window_sums", _window_sums),
        ("ordered_multimap_inversion", _invert_multimap),
        ("sorted_distinct_intersection", _common_sorted),
    ),
}


def _function_name(signature: str) -> str:
    match = re.fullmatch(r"([A-Za-z_]\w*)\([^\n]*\)", signature)
    if not match:
        raise AssertionError(f"invalid generated signature: {signature!r}")
    return match.group(1)


def _verify_code(source: str, function_name: str, tests: list[dict[str, Any]]) -> None:
    namespace: dict[str, Any] = {}
    exec(compile(source, "<generated-finetune-gold>", "exec"), namespace, namespace)
    function = namespace.get(function_name)
    if not callable(function):
        raise AssertionError(f"gold does not define callable {function_name}")
    for index, case in enumerate(tests):
        args = deepcopy(case["args"])
        kwargs = deepcopy(case["kwargs"])
        actual = function(*args, **kwargs)
        if actual != case["expected"]:
            raise AssertionError(
                f"{function_name} test {index} failed: {actual!r} != {case['expected']!r}"
            )


def _code_record(split: str, index: int, seed: int) -> Record:
    builders = _CODE_BUILDERS[split]
    family_name, builder = builders[index % len(builders)]
    signature, requirement, gold, edge_cases, tests = builder(
        _rng(seed, "code", split, family_name, index)
    )
    function_name = _function_name(signature)
    _verify_code(gold, function_name, tests)
    # A family occurs at most twelve times in the default corpus.  Natural
    # opener variation prevents repeated conversations without leaking record
    # IDs or adding meaningless nonces; the examples remain semantic cases
    # generated from the seeded family inputs and verified against the gold.
    family_occurrence = index // len(builders)
    opener = _CODE_OPENERS[family_occurrence % len(_CODE_OPENERS)]
    prompt = (
        f"{opener} the Python function `{signature}`. {requirement}\n"
        "Edge cases:\n"
        + "\n".join(f"- {edge_case}" for edge_case in edge_cases)
    )
    # Dev and calibration deliberately mimic hidden tasks: the model sees only
    # the natural-language specification.  A minority of train records do the
    # same, while the remainder include verified examples for instruction
    # grounding.  All tests remain in metadata regardless of prompt style.
    include_examples = split == "train" and family_occurrence % 3 != 2
    if include_examples:
        examples = "\n".join(
            f"- args={case['args']!r}, kwargs={case['kwargs']!r} -> {case['expected']!r}"
            for case in tests
        )
        prompt += "\nVerification examples:\n" + examples
    return {
        "id": f"ft-code-{split}-{family_name}-{index:04d}",
        "category": "code_generation",
        "family": f"code_{split}_{family_name}",
        "split": split,
        "messages": [
            {"role": "system", "content": _SYSTEM_CODE},
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": gold},
        ],
        "verification": {
            "kind": "python_function",
            "template_signature": f"code:{family_name}",
            "function_name": function_name,
            "signature": signature,
            "edge_cases": edge_cases,
            "tests": tests,
            "prompt_style": "spec_with_examples" if include_examples else "spec_only",
            "mechanically_verified": True,
        },
    }


def _validated_counts(counts: Mapping[str, Mapping[str, int]] | None) -> dict[str, dict[str, int]]:
    resolved = deepcopy(DEFAULT_COUNTS)
    if counts is not None:
        unknown_splits = set(counts) - set(_SPLITS)
        if unknown_splits:
            raise ValueError(f"unknown splits: {sorted(unknown_splits)}")
        for split, values in counts.items():
            unknown_categories = set(values) - {"summary", "code"}
            if unknown_categories:
                raise ValueError(
                    f"unknown categories for {split}: {sorted(unknown_categories)}"
                )
            resolved[split].update(values)
    for split, values in resolved.items():
        for category, count in values.items():
            if isinstance(count, bool) or not isinstance(count, int) or count < 0:
                raise ValueError(f"{split}.{category} must be a non-negative integer")
    return resolved


def generate_summary_code_records(
    *,
    seed: int = 20260713,
    counts: Mapping[str, Mapping[str, int]] | None = None,
) -> list[Record]:
    """Return deterministic, mechanically verified fine-tuning records.

    ``counts`` may override any default split/category count, for example
    ``{"train": {"summary": 8, "code": 12}}``.  Unmentioned values retain
    their defaults.  Pass explicit zeroes when a category should be omitted.
    """

    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer")
    targets = _validated_counts(counts)
    records: list[Record] = []
    for split in _SPLITS:
        for index in range(targets[split]["summary"]):
            families = _SUMMARY_FAMILIES[split]
            kind = families[index % len(families)]
            records.append(_summary_record(split, kind, index, seed))
        for index in range(targets[split]["code"]):
            records.append(_code_record(split, index, seed))

    identifiers = [record["id"] for record in records]
    if len(identifiers) != len(set(identifiers)):
        raise AssertionError("generated record IDs are not unique")
    families_by_split = {
        split: {record["family"] for record in records if record["split"] == split}
        for split in _SPLITS
    }
    for index, left in enumerate(_SPLITS):
        for right in _SPLITS[index + 1 :]:
            overlap = families_by_split[left] & families_by_split[right]
            if overlap:
                raise AssertionError(f"families leaked between {left} and {right}: {overlap}")
    return records


__all__ = ["DEFAULT_COUNTS", "generate_summary_code_records"]
