from src.prompt_eval import VERSIONS, load_eval, load_prompt, parse_output

GOOD = '{"category": "payment", "urgency": "High", "sentiment": "negative", "summary": "x", "suggested_action": "y"}'


def test_eval_set():
    tickets = load_eval()
    assert len(tickets) == 30
    assert len({t["id"] for t in tickets}) == 30


def test_prompts_have_ticket_slot():
    for v in VERSIONS:
        assert "{ticket}" in load_prompt(v)


def test_parse_plain_json():
    r = parse_output(GOOD)
    assert r.category == "PAYMENT"
    assert r.urgency == "high"


def test_parse_with_extra_text_and_tags():
    text = "<reasoning>double charge, money lost</reasoning>\n<json>" + GOOD + "</json>"
    assert parse_output(text).category == "PAYMENT"
    assert parse_output("sure! here it is:\n```json\n" + GOOD + "\n```").sentiment == "negative"


def test_parse_bad_output():
    assert parse_output("no json here") is None
    assert parse_output('{"category": "BILLING", "urgency": "high"}') is None
