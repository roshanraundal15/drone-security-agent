"""Plain-English rule compiler (offline path) and LLM-output validation."""
from drone_agent.rules.engine import Rule
from drone_agent.rules.nl_compiler import compile_offline, compile_rule, rule_to_yaml


def test_pool_after_10pm():
    r = compile_offline("Alert me if anyone is near the pool after 10pm")
    assert r.when.object_type == ["person"] and r.when.zones == ["pool"]
    assert r.when.time_window == ["22:00", "05:59"]


def test_truck_waiting_at_gate():
    r = compile_offline("Tell me if a truck waits at the main gate for more than 5 minutes at night")
    assert r.when.subtype == ["truck"] and r.when.min_dwell_s == 300 and r.when.zones == ["main_gate"]


def test_more_than_twice():
    assert compile_offline("notify me if any car comes more than twice today").when.min_visits_today == 3


def test_urgent_fence_rule_is_critical():
    r = compile_offline("someone climbing the fence - call police immediately")
    assert r.severity.value == "critical" and r.when.activity_in == ["climbing"]
    assert set(r.when.zones) == {"perimeter_north", "perimeter_east", "perimeter_west"}


class FakeLLM:
    def __init__(self, payload):
        self.payload = payload

    def json(self, prompt, system=None, schema=None):
        return self.payload


def test_valid_llm_rule_is_accepted():
    payload = {"id": "pool_night", "when": {"object_type": ["person"], "zones": ["pool"], "time_window": ["22:00", "06:00"]},
               "severity": "high", "message": "{label} at {zone_name}"}
    rule, how = compile_rule("anyone at the pool at night", llm=FakeLLM(payload))
    assert how == "gemini" and isinstance(rule, Rule) and rule.severity.value == "high"


def test_invalid_llm_rule_falls_back_to_offline():
    bad = {"id": "x", "when": {"zones": ["moon_base"]}, "message": "m"}  # unknown zone
    rule, how = compile_rule("anyone at the pool after 10pm", llm=FakeLLM(bad))
    assert how == "offline" and rule.when.zones == ["pool"]
    bad2 = {"id": "x", "when": {"time_window": ["25:99", "x"]}, "message": "m"}
    assert compile_rule("anyone at the pool", llm=FakeLLM(bad2))[1] == "offline"


def test_yaml_round_trip():
    import yaml

    y = rule_to_yaml(compile_offline("log any dog in the back yard"))
    assert Rule(**yaml.safe_load(y)[0]).when.zones == ["back_yard"]
