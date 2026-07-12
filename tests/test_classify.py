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

