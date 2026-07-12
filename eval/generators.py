"""Seeded, mechanically-checkable task families with split isolation."""

from __future__ import annotations

import math
import random
from decimal import Decimal, ROUND_HALF_UP
from typing import Callable

from .schema import (
    CodeRequirement,
    CodeTest,
    ConceptRequirement,
    DatasetSplit,
    EntityRequirement,
    EvalTask,
    FormatRequirement,
    NumberRequirement,
    Rubric,
    TaskCategory,
)


Builder = Callable[[random.Random, int, DatasetSplit], EvalTask]


def _concept(name: str, *alternatives: str) -> ConceptRequirement:
    return ConceptRequirement(name, alternatives)


def _task_id(split: DatasetSplit, family: str, index: int) -> str:
    return f"gen-{split.value}-{family}-{index:03d}"


def _train_inventory(rng: random.Random, index: int, split: DatasetSplit) -> EvalTask:
    base = rng.randrange(12, 51) * 100
    percent = rng.choice((10, 15, 20, 25, 30, 35, 40))
    restock = rng.randrange(2, 13) * 50
    final_sale = rng.randrange(1, 8) * 40
    remaining = base - base * percent // 100 + restock - final_sale
    family = "inventory_sequence"
    prompt = f"A depot has {base:,} units. It sells {percent}% of them, receives {restock} more, then ships {final_sale}. How many units remain?"
    gold = f"{remaining:,} units remain: {base} - {base * percent // 100} + {restock} - {final_sale} = {remaining}."
    return EvalTask(_task_id(split, family, index), prompt, TaskCategory.MATH, split, family, Rubric(numbers=(NumberRequirement(str(remaining), "remaining"),)), gold)


def _dev_floor_boxes(rng: random.Random, index: int, split: DatasetSplit) -> EvalTask:
    length, width = rng.randint(4, 14), rng.randint(3, 10)
    coverage = rng.choice((2, 3, 4, 5))
    price = rng.choice((7, 9, 12, 15))
    boxes = math.ceil(length * width / coverage)
    cost = boxes * price
    family = "floor_coverage_cost"
    prompt = f"A {length} m by {width} m floor uses boxes covering {coverage} m² each. Whole boxes cost ${price} apiece. How many boxes are needed, and what is their total cost?"
    gold = f"The floor needs {boxes} boxes, costing ${cost} in total."
    rubric = Rubric(numbers=(NumberRequirement(str(boxes), "boxes"), NumberRequirement(str(cost), "cost")))
    return EvalTask(_task_id(split, family, index), prompt, TaskCategory.MATH, split, family, rubric, gold)


def _blind_discount_tax(rng: random.Random, index: int, split: DatasetSplit) -> EvalTask:
    price = Decimal(rng.randrange(5, 31) * 10)
    discount = Decimal(rng.choice((10, 15, 20, 25, 30)))
    tax = Decimal(rng.choice((5, 8, 10, 12)))
    discounted = price * (Decimal(1) - discount / 100)
    total = (discounted * (Decimal(1) + tax / 100)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    family = "discount_then_tax"
    prompt = f"An item costs ${price:.2f}. A {discount}% discount is applied, then {tax}% sales tax is charged on the discounted price. What is the final price?"
    gold = f"The final price is ${total:.2f}."
    rubric = Rubric(numbers=(NumberRequirement(str(total), "final price", "0.005"),))
    return EvalTask(_task_id(split, family, index), prompt, TaskCategory.MATH, split, family, rubric, gold)


def _train_pet_logic(rng: random.Random, index: int, split: DatasetSplit) -> EvalTask:
    people = ("Ava", "Ben", "Cleo")
    pets = list(("cat", "dog", "bird"))
    rng.shuffle(pets)
    mapping = dict(zip(people, pets))
    hidden = rng.choice(people)
    clues = [f"{person} owns the {pet}." for person, pet in mapping.items() if person != hidden]
    wrong = rng.choice([pet for pet in pets if pet != mapping[hidden]])
    clues.append(f"{hidden} does not own the {wrong}.")
    rng.shuffle(clues)
    family = "pet_bijection"
    prompt = "Ava, Ben, and Cleo each own a different pet: cat, dog, or bird. " + " ".join(clues) + " Determine every owner's pet; answer as name=pet assignments."
    gold = "; ".join(f"{person}={mapping[person]}" for person in people)
    return EvalTask(_task_id(split, family, index), prompt, TaskCategory.LOGIC, split, family, Rubric(assignments=tuple(mapping.items())), gold)


def _dev_race_order(rng: random.Random, index: int, split: DatasetSplit) -> EvalTask:
    runners = ["Iris", "Jude", "Kian", "Lina"]
    order = runners[:]
    rng.shuffle(order)
    # Position clues are deliberately mixed with a relational clue; together they are unique.
    clues = [f"{order[0]} finished first.", f"{order[3]} finished fourth.", f"{order[1]} finished immediately before {order[2]}."]
    rng.shuffle(clues)
    family = "race_order"
    prompt = "Four runners finished in distinct positions. " + " ".join(clues) + " Give the complete order from first to fourth."
    gold = " > ".join(order)
    return EvalTask(_task_id(split, family, index), prompt, TaskCategory.LOGIC, split, family, Rubric(ordered_items=tuple(order)), gold)


def _blind_truth_count(rng: random.Random, index: int, split: DatasetSplit) -> EvalTask:
    people = ("Mira", "Noah", "Omar")
    predicates = [(positive, person) for positive in (True, False) for person in people]
    while True:
        claims = rng.sample(predicates, 3)
        counts = {holder: sum((holder == person) == positive for positive, person in claims) for holder in people}
        possible_counts = [k for k in range(4) if sum(value == k for value in counts.values()) == 1]
        if possible_counts:
            true_count = rng.choice(possible_counts)
            holder = next(person for person, count in counts.items() if count == true_count)
            break
    statements = [f"Statement {i + 1}: the key is {'with' if positive else 'not with'} {person}." for i, (positive, person) in enumerate(claims)]
    family = "truth_count_key"
    prompt = "Exactly one of Mira, Noah, and Omar has the key. " + " ".join(statements) + f" Exactly {true_count} of these statements are true. Who has the key? Answer holder=name."
    gold = f"holder={holder}"
    return EvalTask(_task_id(split, family, index), prompt, TaskCategory.LOGIC, split, family, Rubric(assignments=(("holder", holder),)), gold)


_TOPICS = (
    ("solar panels", "lower electricity costs", "need sunny roof space"),
    ("bike commuting", "reduces traffic", "requires safe cycling lanes"),
    ("community gardens", "supply fresh produce", "depend on volunteer maintenance"),
    ("digital textbooks", "reduce bag weight", "require reliable devices"),
)


def _train_bullets(rng: random.Random, index: int, split: DatasetSplit) -> EvalTask:
    topic, benefit, constraint = rng.choice(_TOPICS)
    response = rng.choice(("pilot programs", "shared funding", "local training"))
    family = "three_bullet_digest"
    passage = f"The proposal concerns {topic}. Supporters say it {benefit}. Critics note it {constraint}. Organizers are starting {response}."
    prompt = f"Summarize this in exactly three bullet points, each at most 10 words: {passage}"
    gold = f"- {topic.title()} {benefit}.\n- The plan {constraint}.\n- Organizers begin {response}."
    rubric = Rubric(concepts=(_concept("topic", topic), _concept("benefit", benefit), _concept("constraint", constraint), _concept("response", response)), format=FormatRequirement(bullet_count=3, max_words_per_bullet=10))
    return EvalTask(_task_id(split, family, index), prompt, TaskCategory.SUMMARY, split, family, rubric, gold)


def _dev_sentences(rng: random.Random, index: int, split: DatasetSplit) -> EvalTask:
    topic, benefit, constraint = rng.choice(_TOPICS)
    family = "two_sentence_tradeoff"
    passage = f"Cities are considering {topic}. Advocates argue it {benefit}. However, planners warn that it {constraint}."
    prompt = f"Summarize the passage in exactly two sentences, covering both benefit and limitation: {passage}"
    gold = f"Cities are considering {topic} because it {benefit}. The proposal nevertheless {constraint}."
    rubric = Rubric(concepts=(_concept("benefit", benefit), _concept("limitation", constraint)), format=FormatRequirement(sentence_count=2))
    return EvalTask(_task_id(split, family, index), prompt, TaskCategory.SUMMARY, split, family, rubric, gold)


def _blind_numbered(rng: random.Random, index: int, split: DatasetSplit) -> EvalTask:
    actions = rng.sample(("inspect the equipment", "record the readings", "notify the supervisor", "archive the report", "lock the storage room"), 4)
    family = "numbered_action_extraction"
    passage = "The procedure requires staff to " + ", then ".join(actions[:-1]) + f", and finally {actions[-1]}."
    prompt = f"Extract the four actions as exactly four numbered items, each at most 6 words: {passage}"
    gold = "\n".join(f"{i + 1}. {action.capitalize()}." for i, action in enumerate(actions))
    rubric = Rubric(concepts=tuple(_concept(f"action {i + 1}", action) for i, action in enumerate(actions)), format=FormatRequirement(numbered_item_count=4, max_words_per_numbered_item=6))
    return EvalTask(_task_id(split, family, index), prompt, TaskCategory.SUMMARY, split, family, rubric, gold)


def _train_second_largest(rng: random.Random, index: int, split: DatasetSplit) -> EvalTask:
    family = "second_largest_distinct"
    tests = (
        CodeTest(args=([3, 1, 3, 2],), expected=2),
        CodeTest(args=([-5, -1, -3],), expected=-3),
        CodeTest(args=([7, 7, 4, 4],), expected=4),
    )
    prompt = "Write Python function second_largest(nums) returning the second-largest distinct value. Assume at least two distinct values."
    gold = "def second_largest(nums):\n    return sorted(set(nums))[-2]"
    return EvalTask(_task_id(split, family, index), prompt, TaskCategory.CODE, split, family, Rubric(code=CodeRequirement("second_largest", tests)), gold)


def _dev_clamp(rng: random.Random, index: int, split: DatasetSplit) -> EvalTask:
    family = "numeric_clamp"
    tests = (CodeTest(args=(5, 0, 10), expected=5), CodeTest(args=(-2, 0, 10), expected=0), CodeTest(args=(17, 0, 10), expected=10), CodeTest(args=(4, 4, 4), expected=4))
    prompt = "Write Python function clamp(value, low, high) that returns value limited to the inclusive [low, high] range."
    gold = "def clamp(value, low, high):\n    return max(low, min(value, high))"
    return EvalTask(_task_id(split, family, index), prompt, TaskCategory.CODE, split, family, Rubric(code=CodeRequirement("clamp", tests)), gold)


def _blind_rotate(rng: random.Random, index: int, split: DatasetSplit) -> EvalTask:
    family = "rotate_right"
    tests = (CodeTest(args=([1, 2, 3, 4], 1), expected=[4, 1, 2, 3]), CodeTest(args=([1, 2, 3], 5), expected=[2, 3, 1]), CodeTest(args=([], 3), expected=[]), CodeTest(args=([9], 100), expected=[9]))
    prompt = "Write Python function rotate_right(values, k) returning a new list rotated right by k positions. Handle empty lists and k larger than the length."
    gold = "def rotate_right(values, k):\n    if not values:\n        return []\n    k %= len(values)\n    return values[-k:] + values[:-k] if k else list(values)"
    return EvalTask(_task_id(split, family, index), prompt, TaskCategory.CODE, split, family, Rubric(code=CodeRequirement("rotate_right", tests)), gold)


def _factual_from_cards(
    rng: random.Random,
    index: int,
    split: DatasetSplit,
    family: str,
    cards: tuple[tuple[str, str, tuple[ConceptRequirement, ...]], ...],
) -> EvalTask:
    prompt, gold, concepts = rng.choice(cards)
    return EvalTask(_task_id(split, family, index), prompt, TaskCategory.FACTUAL, split, family, Rubric(concepts=concepts), gold)


def _train_factual(rng: random.Random, index: int, split: DatasetSplit) -> EvalTask:
    cards = (
        ("Why does HTTPS protect web traffic better than HTTP? Briefly explain.", "HTTPS uses TLS to encrypt data in transit and authenticate the server, protecting confidentiality and integrity; HTTP sends traffic without those protections.", (_concept("TLS", "TLS"), _concept("encryption", "encrypt"), _concept("authentication", "authenticate"), _concept("integrity", "integrity"))),
        ("Briefly contrast a CPU and a GPU and state the workload each suits.", "A CPU has fewer versatile cores optimized for low-latency sequential work, while a GPU has many parallel units suited to highly parallel workloads.", (_concept("CPU versatile", "versatile cores", "general-purpose cores"), _concept("CPU latency", "low-latency", "sequential work"), _concept("GPU parallel", "many parallel", "massively parallel"))),
    )
    return _factual_from_cards(rng, index, split, "computing_comparisons", cards)


def _dev_factual(rng: random.Random, index: int, split: DatasetSplit) -> EvalTask:
    cards = (
        ("What distinguishes an electrical conductor from an insulator?", "Conductors have mobile charge carriers and allow current to flow readily, whereas insulators strongly resist charge movement.", (_concept("mobile charge", "mobile charge carriers", "free electrons"), _concept("current flows", "current to flow", "conduct electricity"), _concept("insulator resists", "resist charge", "resists current"))),
        ("Explain how series and parallel circuits differ when one component fails.", "A series circuit has one current path, so one open component interrupts the whole circuit; parallel branches provide independent paths, so other branches can continue working.", (_concept("series one path", "one current path", "single path"), _concept("series interruption", "interrupts the whole", "entire circuit stops"), _concept("parallel independent", "independent paths", "other branches"))),
    )
    return _factual_from_cards(rng, index, split, "physical_system_contrasts", cards)


def _blind_factual(rng: random.Random, index: int, split: DatasetSplit) -> EvalTask:
    cards = (
        ("How do photosynthesis and cellular respiration differ in energy flow?", "Photosynthesis stores light energy by producing glucose and oxygen from carbon dioxide and water; cellular respiration releases chemical energy from glucose, commonly using oxygen and producing carbon dioxide and water.", (_concept("photosynthesis stores", "stores light energy", "captures light energy"), _concept("glucose production", "producing glucose", "makes glucose"), _concept("respiration releases", "releases chemical energy", "releases energy from glucose"))),
        ("State two important structural differences between DNA and RNA.", "DNA usually contains deoxyribose and is double-stranded, whereas RNA contains ribose and is usually single-stranded.", (_concept("deoxyribose", "deoxyribose"), _concept("DNA double", "double-stranded", "double stranded"), _concept("ribose", "ribose"), _concept("RNA single", "single-stranded", "single stranded"))),
    )
    return _factual_from_cards(rng, index, split, "biology_process_contrasts", cards)


def _cal_factual(rng: random.Random, index: int, split: DatasetSplit) -> EvalTask:
    cards = (
        ("What is the difference between weather and climate?", "Weather describes short-term atmospheric conditions, while climate describes long-term statistical patterns of weather in a region.", (_concept("weather short term", "short-term atmospheric", "short term atmospheric"), _concept("climate long term", "long-term", "long term"), _concept("statistical pattern", "statistical patterns", "average weather"))),
        ("Why are solar and wind called renewable energy sources?", "Solar and wind are renewable because natural processes replenish their energy flows on human timescales, unlike finite fossil fuels.", (_concept("replenished", "replenish", "naturally renewed"), _concept("human timescale", "human timescales", "quickly relative"), _concept("finite fossil", "finite fossil fuels", "fossil fuels are finite"))),
    )
    return _factual_from_cards(rng, index, split, "earth_energy_concepts", cards)


def _sentiment_task(
    index: int,
    split: DatasetSplit,
    family: str,
    text: str,
    gold: str,
    labels: tuple[str, ...],
    positive: tuple[ConceptRequirement, ...] = (),
    negative: tuple[ConceptRequirement, ...] = (),
    concepts: tuple[ConceptRequirement, ...] = (),
) -> EvalTask:
    prompt = f"Classify as Positive, Negative, or Neutral and give a one-sentence reason: '{text}'"
    rubric = Rubric(concepts=concepts, accepted_labels=labels, positive_evidence=positive, negative_evidence=negative, format=FormatRequirement(sentence_count=1))
    return EvalTask(_task_id(split, family, index), prompt, TaskCategory.SENTIMENT, split, family, rubric, gold)


def _train_sentiment(rng: random.Random, index: int, split: DatasetSplit) -> EvalTask:
    item, praise, flaw = rng.choice((("headphones", "sound is clear", "ear pads feel stiff"), ("lamp", "light is excellent", "switch feels cheap"), ("backpack", "zippers work smoothly", "straps are uncomfortable")))
    text = f"The {item} arrived on time and the {praise}, but the {flaw}."
    gold = f"Neutral — timely delivery and the fact that the {praise} are positives, but the {flaw} is a drawback."
    return _sentiment_task(index, split, "balanced_product_sentiment", text, gold, ("neutral", "positive"), (_concept("positive feature", praise),), (_concept("negative feature", flaw),))


def _dev_sentiment(rng: random.Random, index: int, split: DatasetSplit) -> EvalTask:
    positive = rng.choice((True, False))
    if positive:
        text, evidence, gold, labels = "Support answered immediately and solved everything on the first try.", ("solved everything", "solved the problem"), "Positive — support responded immediately and completely solved the problem.", ("positive",)
    else:
        text, evidence, gold, labels = "The app repeatedly crashed and deleted my unsaved work.", ("crashed", "crashes"), "Negative — repeated crashes caused the user's unsaved work to be lost.", ("negative",)
    return _sentiment_task(index, split, "single_polarity_sentiment", text, gold, labels, concepts=(_concept("sentiment evidence", *evidence),))


def _blind_sentiment(rng: random.Random, index: int, split: DatasetSplit) -> EvalTask:
    positive, negative = rng.choice((("staff were friendly", "service took an hour"), ("room was spotless", "air conditioning was noisy"), ("meal tasted great", "portion was tiny")))
    text = f"The {positive}, although the {negative}."
    gold = f"Neutral — the {positive} was positive, but the {negative} was negative."
    return _sentiment_task(index, split, "service_tradeoff_sentiment", text, gold, ("neutral", "positive"), (_concept("positive side", positive),), (_concept("negative side", negative),))


def _cal_sentiment(rng: random.Random, index: int, split: DatasetSplit) -> EvalTask:
    metric, value = rng.choice((("temperature", "22 degrees"), ("meeting", "forty minutes"), ("shipment", "three boxes")))
    text = f"The report records the {metric} as {value} without offering an opinion."
    gold = f"Neutral — it only reports that the {metric} was {value} and expresses no evaluation."
    return _sentiment_task(index, split, "neutral_report_sentiment", text, gold, ("neutral",), concepts=(_concept("factual report", metric, value),))


def _ner_task(index: int, split: DatasetSplit, family: str, sentence: str, entities: tuple[EntityRequirement, ...]) -> EvalTask:
    prompt = f"Extract every named entity and label it PERSON, ORGANIZATION, LOCATION, or DATE: '{sentence}'"
    gold = "; ".join(f"{entity.text} ({entity.entity_type})" for entity in entities)
    return EvalTask(_task_id(split, family, index), prompt, TaskCategory.NER, split, family, Rubric(entities=entities), gold)


def _train_ner(rng: random.Random, index: int, split: DatasetSplit) -> EvalTask:
    person, org, city, date = rng.choice((("Leah Morgan", "Northstar Labs", "Dublin", "April 8 2025"), ("Ravi Shah", "Pioneer Systems", "Oslo", "June 3 2024")))
    entities = (EntityRequirement(person, "PERSON"), EntityRequirement(org, "ORGANIZATION"), EntityRequirement(city, "LOCATION"), EntityRequirement(date, "DATE"))
    return _ner_task(index, split, "business_announcement_ner", f"On {date}, {person} said {org} would open an office in {city}.", entities)


def _dev_ner(rng: random.Random, index: int, split: DatasetSplit) -> EvalTask:
    person, org, city, date = rng.choice((("Amara Okafor", "Westbridge University", "Nairobi", "September 12 2026"), ("Kenji Mori", "Atlas Institute", "Kyoto", "May 19 2025")))
    entities = (EntityRequirement(person, "PERSON"), EntityRequirement(org, "ORGANIZATION"), EntityRequirement(city, "LOCATION"), EntityRequirement(date, "DATE"))
    return _ner_task(index, split, "academic_event_ner", f"{org} invited {person} to lecture in {city} on {date}.", entities)


def _blind_ner(rng: random.Random, index: int, split: DatasetSplit) -> EvalTask:
    person, org, city, date = rng.choice((("Elena Costa", "Harbor FC", "Lisbon", "January 7 2026"), ("Mateo Ruiz", "Summit United", "Madrid", "August 2 2025")))
    entities = (EntityRequirement(person, "PERSON"), EntityRequirement(org, "ORGANIZATION"), EntityRequirement(city, "LOCATION"), EntityRequirement(date, "DATE"))
    return _ner_task(index, split, "sports_transfer_ner", f"{org} presented {person} in {city} on {date}.", entities)


def _cal_ner(rng: random.Random, index: int, split: DatasetSplit) -> EvalTask:
    person, org, city, date = rng.choice((("Priya Nair", "Orchid Museum", "Bengaluru", "November 4 2026"), ("Lucas Meyer", "Riverside Gallery", "Vienna", "March 18 2025")))
    entities = (EntityRequirement(person, "PERSON"), EntityRequirement(org, "ORGANIZATION"), EntityRequirement(city, "LOCATION"), EntityRequirement(date, "DATE"))
    return _ner_task(index, split, "cultural_opening_ner", f"{person} opened an exhibition at {org} in {city} on {date}.", entities)


def _debug_task(index: int, split: DatasetSplit, family: str, prompt: str, function: str, tests: tuple[CodeTest, ...], gold: str) -> EvalTask:
    return EvalTask(_task_id(split, family, index), prompt, TaskCategory.DEBUG, split, family, Rubric(code=CodeRequirement(function, tests)), gold)


def _train_debug(rng: random.Random, index: int, split: DatasetSplit) -> EvalTask:
    prompt = "Fix this function so it sums every number, returning 0 for an empty list:\n\ndef total(nums):\n    result = 0\n    for n in nums:\n        result += n\n        return result"
    tests = (CodeTest(args=([1, 2, 3],), expected=6), CodeTest(args=([],), expected=0), CodeTest(args=([-2, 5],), expected=3))
    return _debug_task(index, split, "early_return_debug", prompt, "total", tests, "def total(nums):\n    result = 0\n    for n in nums:\n        result += n\n    return result")


def _dev_debug(rng: random.Random, index: int, split: DatasetSplit) -> EvalTask:
    prompt = "Fix this function so it returns only even values:\n\ndef evens(nums):\n    return [n for n in nums if n % 2]"
    tests = (CodeTest(args=([1, 2, 3, 4],), expected=[2, 4]), CodeTest(args=([],), expected=[]), CodeTest(args=([-2, -1, 0],), expected=[-2, 0]))
    return _debug_task(index, split, "predicate_inversion_debug", prompt, "evens", tests, "def evens(nums):\n    return [n for n in nums if n % 2 == 0]")


def _blind_debug(rng: random.Random, index: int, split: DatasetSplit) -> EvalTask:
    prompt = "Fix this function so it counts every occurrence of target:\n\ndef count_items(values, target):\n    count = 0\n    for value in values:\n        count = int(value == target)\n    return count"
    tests = (CodeTest(args=([1, 1, 2, 1], 1), expected=3), CodeTest(args=([], 7), expected=0), CodeTest(args=([2, 3], 1), expected=0))
    return _debug_task(index, split, "counter_reset_debug", prompt, "count_items", tests, "def count_items(values, target):\n    count = 0\n    for value in values:\n        if value == target:\n            count += 1\n    return count")


def _cal_debug(rng: random.Random, index: int, split: DatasetSplit) -> EvalTask:
    prompt = "Fix average so an empty list returns 0 instead of crashing:\n\ndef average(nums):\n    return sum(nums) / len(nums)"
    tests = (CodeTest(args=([2, 4],), expected=3), CodeTest(args=([],), expected=0), CodeTest(args=([-2, 2],), expected=0))
    return _debug_task(index, split, "empty_input_debug", prompt, "average", tests, "def average(nums):\n    return sum(nums) / len(nums) if nums else 0")


def _cal_math(rng: random.Random, index: int, split: DatasetSplit) -> EvalTask:
    speed, hours = rng.randint(30, 90), rng.randint(2, 8)
    distance = speed * hours
    family = "constant_speed_distance"
    prompt = f"A vehicle travels at {speed} km/h for {hours} hours. How far does it travel?"
    return EvalTask(_task_id(split, family, index), prompt, TaskCategory.MATH, split, family, Rubric(numbers=(NumberRequirement(str(distance), "distance"),)), f"It travels {distance} km.")


def _cal_logic(rng: random.Random, index: int, split: DatasetSplit) -> EvalTask:
    names, colors = ("Uma", "Vik", "Wren"), ["red", "blue", "green"]
    rng.shuffle(colors)
    mapping = dict(zip(names, colors))
    family = "color_assignment"
    prompt = f"Uma, Vik, and Wren each choose a different color: red, blue, green. {names[0]} chose {mapping[names[0]]}; {names[1]} chose {mapping[names[1]]}. Give all name=color assignments."
    gold = "; ".join(f"{name}={mapping[name]}" for name in names)
    return EvalTask(_task_id(split, family, index), prompt, TaskCategory.LOGIC, split, family, Rubric(assignments=tuple(mapping.items())), gold)


def _cal_summary(rng: random.Random, index: int, split: DatasetSplit) -> EvalTask:
    topic, benefit, constraint = rng.choice(_TOPICS)
    family = "one_sentence_tradeoff"
    prompt = f"Summarize in exactly one sentence, mentioning both sides: The plan uses {topic}; it {benefit}, but it {constraint}."
    gold = f"The {topic} plan {benefit}, but it {constraint}."
    rubric = Rubric(concepts=(_concept("benefit", benefit), _concept("constraint", constraint)), format=FormatRequirement(sentence_count=1))
    return EvalTask(_task_id(split, family, index), prompt, TaskCategory.SUMMARY, split, family, rubric, gold)


def _cal_code(rng: random.Random, index: int, split: DatasetSplit) -> EvalTask:
    family = "dedupe_preserve_order"
    tests = (CodeTest(args=([3, 1, 3, 2, 1],), expected=[3, 1, 2]), CodeTest(args=([],), expected=[]), CodeTest(args=(["a", "a", "b"],), expected=["a", "b"]))
    prompt = "Write Python function dedupe(values) that removes duplicates while preserving first-occurrence order."
    gold = "def dedupe(values):\n    result = []\n    for value in values:\n        if value not in result:\n            result.append(value)\n    return result"
    return EvalTask(_task_id(split, family, index), prompt, TaskCategory.CODE, split, family, Rubric(code=CodeRequirement("dedupe", tests)), gold)


_BUILDERS: dict[DatasetSplit, tuple[Builder, ...]] = {
    DatasetSplit.TRAIN: (_train_factual, _train_inventory, _train_sentiment, _train_bullets, _train_ner, _train_debug, _train_pet_logic, _train_second_largest),
    DatasetSplit.DEV: (_dev_factual, _dev_floor_boxes, _dev_sentiment, _dev_sentences, _dev_ner, _dev_debug, _dev_race_order, _dev_clamp),
    DatasetSplit.CAL: (_cal_factual, _cal_math, _cal_sentiment, _cal_summary, _cal_ner, _cal_debug, _cal_logic, _cal_code),
    DatasetSplit.BLIND: (_blind_factual, _blind_discount_tax, _blind_sentiment, _blind_numbered, _blind_ner, _blind_debug, _blind_truth_count, _blind_rotate),
}

FAMILY_IDS_BY_SPLIT: dict[DatasetSplit, frozenset[str]] = {
    DatasetSplit.TRAIN: frozenset(("computing_comparisons", "inventory_sequence", "balanced_product_sentiment", "three_bullet_digest", "business_announcement_ner", "early_return_debug", "pet_bijection", "second_largest_distinct")),
    DatasetSplit.DEV: frozenset(("physical_system_contrasts", "floor_coverage_cost", "single_polarity_sentiment", "two_sentence_tradeoff", "academic_event_ner", "predicate_inversion_debug", "race_order", "numeric_clamp")),
    DatasetSplit.CAL: frozenset(("earth_energy_concepts", "constant_speed_distance", "neutral_report_sentiment", "one_sentence_tradeoff", "cultural_opening_ner", "empty_input_debug", "color_assignment", "dedupe_preserve_order")),
    DatasetSplit.BLIND: frozenset(("biology_process_contrasts", "discount_then_tax", "service_tradeoff_sentiment", "numbered_action_extraction", "sports_transfer_ner", "counter_reset_debug", "truth_count_key", "rotate_right")),
}


def generate_objective_bank(split: DatasetSplit | str, *, seed: int = 0, per_family: int = 12) -> tuple[EvalTask, ...]:
    split = DatasetSplit(split)
    if split not in _BUILDERS:
        raise ValueError("generated banks support train, dev, cal, and blind splits only")
    if per_family < 1:
        raise ValueError("per_family must be positive")
    rng = random.Random(seed)
    tasks = tuple(builder(rng, index, split) for builder in _BUILDERS[split] for index in range(per_family))
    if {task.family_id for task in tasks} != FAMILY_IDS_BY_SPLIT[split]:
        raise AssertionError("generator family registry drift")
    return tasks
