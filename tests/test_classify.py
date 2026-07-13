from app.classify import Category, classify_prompt


def test_explicit_categories_take_precedence():
    cases = {
        "Summarize this in exactly two sentences: 10 people wrote code.": Category.SUMMARY,
        "Classify the sentiment as Positive, Negative, or Neutral: fine": Category.SENTIMENT,
        "Extract named entities and label PERSON, ORGANIZATION, LOCATION, DATE": Category.NER,
        "Fix the bug in def get_max(nums): return nums[0]": Category.DEBUG,
        "Write a Python function that returns the median.": Category.CODE,
        "Three people each own a different pet. Who owns the cat?": Category.LOGIC,
        "A shop has 240 items and sells 15%. How many remain?": Category.MATH,
    }
    for prompt, expected in cases.items():
        assert classify_prompt(prompt).category is expected


def test_factual_is_conservative_fallback():
    assert classify_prompt("Explain the difference between RAM and ROM.").category is Category.FACTUAL


def test_action_extraction_is_a_constrained_summary():
    prompt = "Extract exactly three actions from the passage as numbered items."
    assert classify_prompt(prompt).category is Category.SUMMARY


def test_distinct_position_ordering_is_logic():
    prompt = (
        "Five runners occupy distinct positions. Use every clue to determine the "
        "complete order."
    )
    assert classify_prompt(prompt).category is Category.LOGIC


def test_projection_and_equation_quantity_questions_are_math():
    prompts = (
        "A town has 20,000 residents, then grows 4% and 3%. What is the final population?",
        "An account starts at $1,000 and gains 5% twice. What is the balance?",
        "Adding 7 to a number and tripling gives 45. What is the number?",
    )
    for prompt in prompts:
        assert classify_prompt(prompt).category is Category.MATH

    assert classify_prompt(
        "A service charges $10 for the first 5 units and $3 for each additional "
        "unit. What does 12 units cost?"
    ).category is Category.MATH
