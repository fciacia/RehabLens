from rehab.rules import rule_failures


def test_rule_failures():
    rules = [{"feature": "knee_min", "max": 130.0}, {"feature": "trunk_max", "max": 60.0}]
    assert rule_failures({"knee_min": 140.0, "trunk_max": 30.0}, rules) == ["knee_min"]
    assert rule_failures({"knee_min": 95.0, "trunk_max": 70.0}, rules) == ["trunk_max"]
    assert rule_failures({"knee_min": float("nan")}, rules) == []
    assert rule_failures({"knee_min": 10.0}, [{"feature": "knee_min", "min": 20.0}]) == ["knee_min"]


def test_shallow_rule():
    rules = [{"feature": "knee_min", "max": 130.0}, {"feature": "knee_min", "if_shallow": True}]
    assert rule_failures({"knee_min": 125.0}, rules) == []
    assert rule_failures({"knee_min": 125.0}, rules, shallow=True) == ["knee_min"]
    assert rule_failures({"knee_min": 140.0}, rules, shallow=True) == ["knee_min"]
