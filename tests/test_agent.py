"""Agent Q&A (offline agent: deterministic, no API key) incl. follow-up questions."""
import pytest

from drone_agent.agent.offline_agent import OfflineAgent
from drone_agent.agent.timeparse import parse_time_ranges
from drone_agent.agent.tools import SecurityTools


@pytest.fixture()
def agent(processed_day):
    return OfflineAgent(processed_day[0].index)


def test_show_all_truck_events(agent):
    ans = agent.ask("Show all truck events")
    assert "Blue Ford F150" in ans and "09:12" in ans and "12:00" in ans


def test_what_objects_were_in_the_video(agent):
    ans = agent.ask("What objects were in the video?")
    for label in ("Blue Ford F150", "Silver Toyota Camry", "Person in black hoodie", "Smoke"):
        assert label in ans


def test_follow_up_question_uses_conversation_context(agent):
    first = agent.ask("When did the blue F150 arrive?")
    assert "09:12" in first and "12:00" in first
    follow = agent.ask("when did it leave?")
    assert "10:30" in follow and "17:00" in follow


def test_alerts_question_with_time_filter(agent):
    ans = agent.ask("Any alerts at night?")
    assert "loitering" in ans and "Perimeter breach" in ans
    assert "Fire/smoke" not in ans  # 18:40 is evening, not night


def test_zone_and_time_filtered_object_question(agent):
    ans = agent.ask("Was anyone at the pool after 10pm?")
    assert "white t-shirt" in ans and "23:40" in ans


def test_one_sentence_summary(agent):
    assert agent.ask("Summarize the day in one sentence").startswith("Across")


def test_plate_lookup(agent):
    assert "Toyota Camry" in agent.ask("Find the car with plate MH02CD5678")


def test_tools_return_small_payloads(processed_day):
    t = SecurityTools(processed_day[0].index)
    assert len(t.find_objects("person")["events"]) <= 30
    assert len(t.search_frames("anything")) <= 8


@pytest.mark.parametrize("text,expected", [
    ("between 9 and 11", [("09:00", "11:00")]),
    ("after 10pm", [("22:00", "23:59")]),
    ("before 6am", [("00:00", "06:00")]),
    ("between 11pm and 2am", [("23:00", "23:59"), ("00:00", "02:00")]),
    ("at night", [("00:00", "05:30"), ("22:00", "23:59")]),
    ("show trucks", []),
])
def test_time_parsing(text, expected):
    assert parse_time_ranges(text) == expected


def test_langchain_tools_build_if_installed(processed_day):
    pytest.importorskip("langchain_core")
    from drone_agent.agent.langchain_agent import build_system_prompt, make_langchain_tools

    tools = make_langchain_tools(processed_day[0].index)
    assert {t.name for t in tools} >= {"find_objects", "get_alerts", "entity_history"}
    assert "ALERTS" in build_system_prompt(processed_day[0].index)
