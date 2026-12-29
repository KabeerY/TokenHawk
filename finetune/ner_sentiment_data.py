"""Verified, structurally split-isolated SFT records for NER and sentiment.

The builders return framework-neutral dictionaries containing the exact chat
messages used by the local production boundary.  Gold answers are generated
only from source-exact spans or evidence atoms, and every record carries a
mechanically derived template signature.  That signature lets the dataset
verifier reject structural leakage even when two families have different
human-readable names.

No model, network, or external dataset is used.  Generation is deterministic
under a fixed seed and all requested counts are exact.
"""

from __future__ import annotations

from collections.abc import Iterable
import hashlib
from itertools import combinations, product
import json
import random
from typing import Any


DEFAULT_SEED = 20260713
_SPLITS = ("train", "dev", "cal")

# Intentionally identical to app.local_llama's production chat instructions.
_NER_SYSTEM = (
    "Extract every named entity requested, preserve exact spans, use only the "
    "requested entity types, and add no commentary."
)
_SENTIMENT_SYSTEM = (
    "Classify sentiment. Return JSON only with l as Positive, Negative, Neutral, or Mixed; "
    "p as positive evidence, n as negative evidence, and u as neutral/context evidence. "
    "Include every relevant polarity and keep evidence concise."
)
_NER_PROMPT = (
    "Extract every named entity and label it PERSON, ORGANIZATION, LOCATION, or DATE: '{source}'"
)
_SENTIMENT_PROMPT = (
    "Classify as Positive, Negative, or Neutral and give a one-sentence reason: '{source}'"
)


_NER_BANKS: dict[str, dict[str, tuple[str, ...] | tuple[tuple[str, str], ...]]] = {
    "train": {
        "people": (
            "Amina Yusuf",
            "Daniel Cho",
            "Elena Petrov",
            "Hugo Martins",
            "Mei Lin",
            "Noah Williams",
        ),
        "orgs": (
            "Aurora Labs",
            "Bluebird Institute",
            "Cedar Foundation",
            "Delta University",
            "Evergreen Agency",
            "Frontier Labs",
        ),
        "nested_orgs": (
            ("Accra Climate Institute", "Accra"),
            ("Berlin Science Foundation", "Berlin"),
            ("Lima Research Labs", "Lima"),
            ("Osaka Technology University", "Osaka"),
            ("Tallinn Data Agency", "Tallinn"),
            ("Toronto Policy Institute", "Toronto"),
        ),
        "locations": ("Boston", "Jakarta", "Lisbon", "Prague", "Seoul", "Sydney"),
        "dates": (
            "February 6 2025",
            "April 17 2026",
            "June 9 2024",
            "August 21 2025",
            "October 3 2026",
            "December 12 2024",
        ),
    },
    "dev": {
        "people": (
            "Beatriz Silva",
            "Chen Wei",
            "Farah Rahman",
            "Jonas Berg",
            "Laila Mensah",
            "Owen Murphy",
        ),
        "orgs": (
            "Granite Labs",
            "Horizon Institute",
            "Ion Foundation",
            "Juniper University",
            "Keystone Agency",
            "Lantern Labs",
        ),
        "nested_orgs": (
            ("Bengaluru Research Labs", "Bengaluru"),
            ("Cairo Health Institute", "Cairo"),
            ("Helsinki Education Foundation", "Helsinki"),
            ("Nairobi Policy Agency", "Nairobi"),
            ("Quito Science University", "Quito"),
            ("Warsaw Mobility Institute", "Warsaw"),
        ),
        "locations": ("Athens", "Bogota", "Cape Town", "Dublin", "Kyoto", "Reykjavik"),
        "dates": (
            "January 14 2027",
            "March 25 2025",
            "May 8 2026",
            "July 19 2027",
            "September 2 2025",
            "November 30 2026",
        ),
    },
    "cal": {
        "people": (
            "Camila Torres",
            "Darius King",
            "Ines Laurent",
            "Kofi Boateng",
            "Priya Menon",
            "Tomas Novak",
        ),
        "orgs": (
            "Maple Labs",
            "Northstar Institute",
            "Orchid Foundation",
            "Pioneer University",
            "Quartz Agency",
            "Riverstone Labs",
        ),
        "nested_orgs": (
            ("Amsterdam Energy Institute", "Amsterdam"),
            ("Doha Cultural Foundation", "Doha"),
            ("Geneva Safety Agency", "Geneva"),
            ("Manila Language University", "Manila"),
            ("Riga Computing Labs", "Riga"),
            ("Santiago Water Institute", "Santiago"),
        ),
        "locations": ("Brussels", "Chennai", "Marrakesh", "Melbourne", "Stockholm", "Zurich"),
        "dates": (
            "February 11 2028",
            "April 4 2027",
            "June 23 2026",
            "August 15 2028",
            "October 27 2027",
            "December 1 2026",
        ),
    },
}


# Family names describe actual structures and intentionally contain no split
# marker.  No family or normalized template is reused in another split.
_NER_FAMILIES: dict[str, tuple[str, ...]] = {
    "train": (
        "chronological_lab_announcement",
        "employment_with_date_postscript",
        "forum_delegate_with_nested_institute",
        "agency_briefing_destination",
    ),
    "dev": (
        "location_leading_appointment",
        "effective_date_partnership",
        "conference_quote_with_nested_foundation",
        "campus_hosted_visit",
    ),
    "cal": (
        "parenthetical_city_launch",
        "interrupted_director_clause",
        "summit_statement_with_nested_agency",
        "meeting_subject_inversion",
    ),
}


_SENTIMENT_BANKS: dict[str, dict[str, tuple[str, ...]]] = {
    "train": {
        "subjects": ("camera", "headset", "laptop", "speaker", "tablet", "watch"),
        "positive": (
            "setup finished in minutes",
            "battery lasted all weekend",
            "instructions were clear",
            "support replied immediately",
            "build felt sturdy",
            "delivery arrived early",
            "controls were intuitive",
            "performance stayed smooth",
        ),
        "negative": (
            "the screen flickered repeatedly",
            "the charger stopped working",
            "the case cracked on day two",
            "support ignored three messages",
            "setup failed twice",
            "the controls lagged badly",
            "delivery was five days late",
            "the battery drained by noon",
        ),
        "neutral": (
            "the box contained two cables",
            "the device weighs 420 grams",
            "the warranty lasts one year",
            "the manual has thirty pages",
            "the package arrived on Tuesday",
            "the model is available in two colors",
            "the update requires 800 megabytes",
            "the session lasted forty minutes",
        ),
    },
    "dev": {
        "subjects": ("desk lamp", "keyboard", "router", "scanner", "smart speaker", "webcam"),
        "positive": (
            "assembly took less than a minute",
            "the controls responded precisely",
            "the connection remained stable",
            "the finish looked durable",
            "the software recognized it immediately",
            "customer service solved the issue",
            "the order arrived perfectly packed",
            "daily performance stayed consistent",
        ),
        "negative": (
            "the power cable came loose",
            "the controls stopped responding",
            "the connection dropped hourly",
            "the housing scratched immediately",
            "the software crashed twice",
            "the replacement never arrived",
            "the package was badly dented",
            "daily performance became erratic",
        ),
        "neutral": (
            "the package includes two adapters",
            "the casing measures thirty centimeters",
            "the device has three operating modes",
            "the manual lists twelve commands",
            "the unit connects through USB-C",
            "the box contains a mounting bracket",
            "the receipt lists a two-year warranty",
            "the delivery occurred at 3 PM",
        ),
    },
    "cal": {
        "subjects": (
            "air purifier",
            "monitor",
            "projector",
            "security camera",
            "smart lock",
            "thermostat",
        ),
        "positive": (
            "initial setup took five minutes",
            "the controls reacted instantly",
            "daily operation stayed reliable",
            "the display remained easy to read",
            "the enclosure felt solid",
            "the companion app connected immediately",
            "support resolved the problem within an hour",
            "the shipment arrived without damage",
        ),
        "negative": (
            "the fan rattled at night",
            "the controls missed several presses",
            "the connection failed each morning",
            "the display froze without warning",
            "the enclosure developed a crack",
            "the companion app lost its settings",
            "support never answered the complaint",
            "the shipment arrived with a broken part",
        ),
        "neutral": (
            "the package contains two cables",
            "the warranty covers twenty-four months",
            "the unit records hourly readings",
            "the enclosure is available in black or white",
            "the manual contains forty pages",
            "the device supports three user profiles",
            "the installation appointment lasted one hour",
            "the invoice lists three components",
        ),
    },
}


_SENTIMENT_FAMILIES: dict[str, dict[str, str]] = {
    "train": {
        "positive": "explicit_praise_causal",
        "negative": "explicit_complaint_causal",
        "neutral": "opinion_free_report",
        "mixed": "declared_product_tradeoff",
    },
    "dev": {
        "positive": "recommendation_after_use",
        "negative": "return_request_after_use",
        "neutral": "two_part_specification_listing",
        "mixed": "concessive_review_composition",
    },
    "cal": {
        "positive": "implicit_parallel_benefits",
        "negative": "implicit_usage_failures",
        "neutral": "implicit_inventory_statement",
        "mixed": "implicit_adversative_outcome",
    },
}


def _validate_split(split: str) -> str:
    if split not in _SPLITS:
        raise ValueError(f"unsupported split: {split!r}")
    return split


def _validate_count(count: int) -> int:
    if isinstance(count, bool) or not isinstance(count, int) or count < 0:
        raise ValueError("count must be a non-negative integer")
    return count


def _family_seed(seed: int, split: str, family: str) -> int:
    material = f"{seed}:{split}:{family}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(material).digest()[:8], "big")


def _quotas(total: int, families: tuple[str, ...]) -> dict[str, int]:
    base, remainder = divmod(total, len(families))
    return {
        family: base + (1 if index < remainder else 0)
        for index, family in enumerate(families)
    }


def _choose_candidates(
    candidates: Iterable[tuple[str, ...]], count: int, *, seed: int
) -> list[tuple[str, ...]]:
    pool = list(candidates)
    if count > len(pool):
        raise ValueError(f"requested {count} records from a {len(pool)}-record family")
    random.Random(seed).shuffle(pool)
    return pool[:count]


def _template_signature(
    source: str, slots: Iterable[tuple[int, int, str]]
) -> str:
    """Replace verified non-overlapping source ranges with semantic slots."""

    ordered = sorted(slots)
    cursor = 0
    pieces: list[str] = []
    for start, end, label in ordered:
        if start < cursor or start < 0 or end <= start or end > len(source):
            raise AssertionError("template slots overlap or are outside the source")
        pieces.extend((source[cursor:start], "{" + label + "}"))
        cursor = end
    pieces.append(source[cursor:])
    return "".join(pieces)


def _entity_spans(
    source: str, ordered_entities: tuple[tuple[str, str], ...]
) -> list[dict[str, Any]]:
    """Locate ordered spans, including a place repeated inside a later org."""

    cursor = 0
    spans: list[dict[str, Any]] = []
    seen: set[tuple[str, str, int, int]] = set()
    for text, entity_type in ordered_entities:
        start = source.find(text, cursor)
        if start < 0:
            raise AssertionError(f"entity {text!r} is not an ordered source span")
        end = start + len(text)
        key = (text, entity_type, start, end)
        if key in seen:
            raise AssertionError("duplicate NER span")
        if entity_type not in {"PERSON", "ORGANIZATION", "LOCATION", "DATE"}:
            raise AssertionError("unsupported NER type")
        seen.add(key)
        spans.append({"text": text, "type": entity_type, "start": start, "end": end})
        cursor = end
    return spans


def _ner_record(
    *,
    split: str,
    family: str,
    ordinal: int,
    source: str,
    entities: tuple[tuple[str, str], ...],
) -> dict[str, Any]:
    spans = _entity_spans(source, entities)
    signature = _template_signature(
        source,
        ((span["start"], span["end"], span["type"]) for span in spans),
    )
    assistant = "; ".join(f"{span['type']}: {span['text']}" for span in spans)
    return {
        "id": f"ft-{split}-ner-{family}-{ordinal:04d}",
        "category": "named_entity_recognition",
        "family": family,
        "split": split,
        "messages": [
            {"role": "system", "content": _NER_SYSTEM},
            {"role": "user", "content": _NER_PROMPT.format(source=source)},
            {"role": "assistant", "content": assistant},
        ],
        "verification": {
            "kind": "ner_exact_spans",
            "source": source,
            "entities": spans,
            "template_signature": signature,
            "allow_extras": False,
            "allow_duplicates": False,
        },
    }


def _ner_source(
    split: str,
    family: str,
    values: tuple[str, ...],
) -> tuple[str, tuple[tuple[str, str], ...]]:
    date, person = values[:2]
    if "nested" in family:
        org, location = values[2:]
    else:
        org, location = values[2:]

    if family == "chronological_lab_announcement":
        source = f"On {date}, {person} announced that {org} would open a laboratory in {location}."
        entities = ((date, "DATE"), (person, "PERSON"), (org, "ORGANIZATION"), (location, "LOCATION"))
    elif family == "employment_with_date_postscript":
        source = f"{person} joined {org} in {location}; the appointment began on {date}."
        entities = ((person, "PERSON"), (org, "ORGANIZATION"), (location, "LOCATION"), (date, "DATE"))
    elif family == "forum_delegate_with_nested_institute":
        source = f"At a policy forum in {location} on {date}, {person} represented {org}."
        entities = ((location, "LOCATION"), (date, "DATE"), (person, "PERSON"), (org, "ORGANIZATION"))
    elif family == "agency_briefing_destination":
        source = f"{org} sent {person} to a briefing in {location} on {date}."
        entities = ((org, "ORGANIZATION"), (person, "PERSON"), (location, "LOCATION"), (date, "DATE"))
    elif family == "location_leading_appointment":
        source = f"In {location}, {org} appointed {person} on {date}."
        entities = ((location, "LOCATION"), (org, "ORGANIZATION"), (person, "PERSON"), (date, "DATE"))
    elif family == "effective_date_partnership":
        source = f"A partnership signed by {person} for {org} in {location} takes effect {date}."
        entities = ((person, "PERSON"), (org, "ORGANIZATION"), (location, "LOCATION"), (date, "DATE"))
    elif family == "conference_quote_with_nested_foundation":
        source = f"During a research conference in {location}, {person} said on {date} that {org} would expand."
        entities = ((location, "LOCATION"), (person, "PERSON"), (date, "DATE"), (org, "ORGANIZATION"))
    elif family == "campus_hosted_visit":
        source = f"For a visit dated {date}, the campus in {location} welcomed {person} on behalf of {org}."
        entities = ((date, "DATE"), (location, "LOCATION"), (person, "PERSON"), (org, "ORGANIZATION"))
    elif family == "parenthetical_city_launch":
        source = f"{person} launched a new office for {org} ({location}) on {date}."
        entities = ((person, "PERSON"), (org, "ORGANIZATION"), (location, "LOCATION"), (date, "DATE"))
    elif family == "interrupted_director_clause":
        source = f"{person}, who moved to {location} on {date}, became director of {org}."
        entities = ((person, "PERSON"), (location, "LOCATION"), (date, "DATE"), (org, "ORGANIZATION"))
    elif family == "summit_statement_with_nested_agency":
        source = f"Speaking at a technology summit on {date}, {person} confirmed that {org} is based in {location}."
        entities = ((date, "DATE"), (person, "PERSON"), (org, "ORGANIZATION"), (location, "LOCATION"))
    elif family == "meeting_subject_inversion":
        source = f"A meeting in {location} brought {org} and {person} together on {date}."
        entities = ((location, "LOCATION"), (org, "ORGANIZATION"), (person, "PERSON"), (date, "DATE"))
    else:  # pragma: no cover - internal family table is exhaustive
        raise AssertionError(f"unknown NER family: {family}")
    return source, entities


def generate_ner_records(
    split: str, count: int, *, seed: int = DEFAULT_SEED
) -> list[dict[str, Any]]:
    """Generate exactly ``count`` mechanically verified NER records."""

    split = _validate_split(split)
    count = _validate_count(count)
    bank = _NER_BANKS[split]
    families = _NER_FAMILIES[split]
    quotas = _quotas(count, families)
    records: list[dict[str, Any]] = []

    for family in families:
        if "nested" in family:
            candidates = (
                (date, person, org, location)
                for date, person, (org, location) in product(
                    bank["dates"], bank["people"], bank["nested_orgs"]
                )
            )
        else:
            candidates = product(bank["dates"], bank["people"], bank["orgs"], bank["locations"])
        chosen = _choose_candidates(
            candidates,
            quotas[family],
            seed=_family_seed(seed, split, family),
        )
        for ordinal, values in enumerate(chosen):
            source, entities = _ner_source(split, family, values)
            records.append(
                _ner_record(
                    split=split,
                    family=family,
                    ordinal=ordinal,
                    source=source,
                    entities=entities,
                )
            )
    return records


def _sentiment_record(
    *,
    split: str,
    family: str,
    ordinal: int,
    subject: str,
    source: str,
    label: str,
    positive: tuple[str, ...] = (),
    negative: tuple[str, ...] = (),
    neutral: tuple[str, ...] = (),
) -> dict[str, Any]:
    atoms = positive + negative + neutral
    if not atoms or len(atoms) != len(set(atoms)):
        raise AssertionError("sentiment evidence atoms must be non-empty and unique")
    if subject not in source or any(atom not in source for atom in atoms):
        raise AssertionError("sentiment subject and atoms must be exact source fragments")
    atom_slots = (
        *((source.index(atom), source.index(atom) + len(atom), "P") for atom in positive),
        *((source.index(atom), source.index(atom) + len(atom), "N") for atom in negative),
        *((source.index(atom), source.index(atom) + len(atom), "U") for atom in neutral),
    )
    subject_start = source.index(subject)
    signature = _template_signature(
        source,
        ((subject_start, subject_start + len(subject), "SUBJECT"), *atom_slots),
    )
    payload = {"l": label, "p": list(positive), "n": list(negative), "u": list(neutral)}
    return {
        "id": f"ft-{split}-sentiment-{family}-{ordinal:04d}",
        "category": "sentiment_classification",
        "family": family,
        "split": split,
        "messages": [
            {"role": "system", "content": _SENTIMENT_SYSTEM},
            {"role": "user", "content": _SENTIMENT_PROMPT.format(source=source)},
            {
                "role": "assistant",
                "content": json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
            },
        ],
        "verification": {
            "kind": "sentiment_atoms",
            "source": source,
            "subject": subject,
            "label": label,
            "positive_atoms": list(positive),
            "negative_atoms": list(negative),
            "neutral_atoms": list(neutral),
            "template_signature": signature,
            "require_all_atoms": True,
        },
    }


def _sentiment_source(
    split: str,
    label_key: str,
    subject: str,
    first: str,
    second: str,
) -> str:
    if split == "train":
        if label_key == "positive":
            return f"The {subject} impressed me because {first}, and {second}."
        if label_key == "negative":
            return f"The {subject} disappointed me because {first}, and {second}."
        if label_key == "neutral":
            return f"The report says {first} and {second}; it offers no opinion about the {subject}."
        return f"The {subject} was a mixed experience: {first}, but {second}."
    if split == "dev":
        if label_key == "positive":
            return f"After a week with the {subject}, I would recommend it: {first}, and {second}."
        if label_key == "negative":
            return f"After a week with the {subject}, I want to return it: {first}, and {second}."
        if label_key == "neutral":
            return f"For the {subject}, the listing states {first}; it also states {second}."
        return f"With the {subject}, {first}, although {second}."
    # Calibration deliberately contains no fixed praise/complaint/neutral/mixed
    # cue. Positive, negative, and neutral examples use the same composition,
    # so only the held-out evidence determines their labels. The adversative
    # mixed form mirrors the organizers' retired review style.
    connector = "but" if label_key == "mixed" else "and"
    return f"For the {subject}, {first}, {connector} {second}."


def generate_sentiment_records(
    split: str, count: int, *, seed: int = DEFAULT_SEED
) -> list[dict[str, Any]]:
    """Generate exactly ``count`` source-grounded sentiment JSON records."""

    split = _validate_split(split)
    count = _validate_count(count)
    bank = _SENTIMENT_BANKS[split]
    labels = ("positive", "negative", "neutral", "mixed")
    quotas = _quotas(count, labels)
    records: list[dict[str, Any]] = []

    for label_key in labels:
        family = _SENTIMENT_FAMILIES[split][label_key]
        if label_key == "positive":
            candidates = (
                (subject, first, second)
                for subject in bank["subjects"]
                for first, second in combinations(bank["positive"], 2)
            )
        elif label_key == "negative":
            candidates = (
                (subject, first, second)
                for subject in bank["subjects"]
                for first, second in combinations(bank["negative"], 2)
            )
        elif label_key == "neutral":
            candidates = (
                (subject, first, second)
                for subject in bank["subjects"]
                for first, second in combinations(bank["neutral"], 2)
            )
        else:
            candidates = product(bank["subjects"], bank["positive"], bank["negative"])
        chosen = _choose_candidates(
            candidates,
            quotas[label_key],
            seed=_family_seed(seed, split, family),
        )
        for ordinal, (subject, first, second) in enumerate(chosen):
            source = _sentiment_source(split, label_key, subject, first, second)
            kwargs: dict[str, tuple[str, ...]]
            if label_key == "positive":
                label, kwargs = "Positive", {"positive": (first, second)}
            elif label_key == "negative":
                label, kwargs = "Negative", {"negative": (first, second)}
            elif label_key == "neutral":
                label, kwargs = "Neutral", {"neutral": (first, second)}
            else:
                label, kwargs = "Mixed", {"positive": (first,), "negative": (second,)}
            records.append(
                _sentiment_record(
                    split=split,
                    family=family,
                    ordinal=ordinal,
                    subject=subject,
                    source=source,
                    label=label,
                    **kwargs,
                )
            )
    return records


def generate_ner_sentiment_records(
    *,
    train_per_category: int = 160,
    dev_per_category: int = 48,
    cal_per_category: int = 48,
    seed: int = DEFAULT_SEED,
) -> list[dict[str, Any]]:
    """Build the default 512-record NER/sentiment challenger bank."""

    counts = {
        "train": _validate_count(train_per_category),
        "dev": _validate_count(dev_per_category),
        "cal": _validate_count(cal_per_category),
    }
    records: list[dict[str, Any]] = []
    for split in _SPLITS:
        records.extend(generate_ner_records(split, counts[split], seed=seed))
        records.extend(generate_sentiment_records(split, counts[split], seed=seed))
    ids = [record["id"] for record in records]
    if len(ids) != len(set(ids)):
        raise AssertionError("generated fine-tuning record IDs are not unique")
    return records


__all__ = [
    "DEFAULT_SEED",
    "generate_ner_records",
    "generate_ner_sentiment_records",
    "generate_sentiment_records",
]
