"""Ca ngoài dataset: tên/nơi ở/nghề khác, correction cách nói khác, nhiễu, và đối chứng bonus B1/B2."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from agent_advanced import AdvancedAgent
from config import load_config
from memory_store import extract_profile_updates


def cfg(tmp_path: Path, **overrides):
    config = load_config(tmp_path)
    return replace(config, state_dir=tmp_path / "state", compact_threshold_tokens=80, compact_keep_messages=2, **overrides)


def ask(agent, user, thread, message):
    return agent.reply(user, thread, message)["response"].casefold()


def test_other_names_cities_and_profession(tmp_path):
    agent = AdvancedAgent(cfg(tmp_path), force_offline=True)
    agent.reply("u", "a", "Mình tên là Minh Thư. Mình đang sống ở Cần Thơ và làm data scientist.")
    answer = ask(agent, "u", "b", "Mình tên gì, ở đâu và làm nghề gì?")
    assert "minh thư" in answer and "cần thơ" in answer and "data scientist" in answer


def test_correction_with_different_wording_drops_old_value(tmp_path):
    agent = AdvancedAgent(cfg(tmp_path), force_offline=True)
    agent.reply("u", "a", "Mình ở Hải Phòng. Mình làm backend developer.")
    agent.reply("u", "a", "Mình dọn nhà rồi, giờ mình sống ở Đà Lạt chứ không còn ở Hải Phòng nữa.")
    agent.reply("u", "a", "Mình không còn làm backend developer nữa, giờ chuyển sang data analyst.")
    answer = ask(agent, "u", "fresh", "Hiện tại mình ở đâu và làm nghề gì?")
    assert "đà lạt" in answer and "data analyst" in answer
    assert "hải phòng" not in answer and "backend developer" not in answer


def test_questions_trips_and_jokes_do_not_become_facts(tmp_path):
    agent = AdvancedAgent(cfg(tmp_path), force_offline=True)
    agent.reply("u", "a", "Mình đang sống ở Huế.")
    agent.reply("u", "a", "Mình có đang ở Singapore không?")
    agent.reply("u", "a", "Tuần sau mình đi công tác ở Tokyo.")
    agent.reply("u", "a", "Seoul chỉ là nơi mình đi họp thôi.")
    assert "huế" in ask(agent, "u", "fresh", "Mình đang sống ở đâu?")
    profile = agent.profile_store.read_text("u").casefold()
    assert "singapore" not in profile and "tokyo" not in profile and "seoul" not in profile


def test_b1_confidence_threshold_before_after(tmp_path):
    hedge = "Hình như mình đang sống ở Hà Nội thì phải."
    assert extract_profile_updates(hedge) == {}  # ngưỡng mặc định 0.7 loại câu rào đón
    assert extract_profile_updates(hedge, min_confidence=0.3).get("location") == "Hà Nội"

    answers = {}
    for threshold in (0.3, 0.7):
        agent = AdvancedAgent(cfg(tmp_path / str(threshold), confidence_threshold=threshold), force_offline=True)
        agent.reply("u", "a", "Mình ở Huế.")
        agent.reply("u", "a", hedge)
        answers[threshold] = ask(agent, "u", "fresh", "Mình đang ở đâu?")
    assert "hà nội" in answers[0.3]  # ngưỡng thấp: fact không chắc chắn ghi đè fact thật
    assert "huế" in answers[0.7] and "hà nội" not in answers[0.7]


def test_b2_decay_forgets_stale_interest_but_keeps_core_facts(tmp_path):
    def run(idle):
        agent = AdvancedAgent(cfg(tmp_path / f"idle-{idle}"), force_offline=True)
        agent.decay_max_idle_turns = idle
        agent.reply("u", "a", "Mình tên là Lan Anh. Mình thích Rust.")
        for _ in range(6):
            agent.reply("u", "a", "Hôm nay trời đẹp.")
        return ask(agent, "u", "fresh", "Nhắc lại tên và mối quan tâm của mình.")

    without_decay, with_decay = run(None), run(3)
    assert "rust" in without_decay
    assert "rust" not in with_decay and "lan anh" in with_decay  # quên sở thích cũ, giữ tên


def test_b2_decay_keeps_repeated_interest(tmp_path):
    agent = AdvancedAgent(cfg(tmp_path), force_offline=True)
    agent.decay_max_idle_turns = 3
    agent.reply("u", "a", "Mình thích Rust.")
    agent.reply("u", "a", "Mình thích Rust.")  # nhắc lại → seen=2, không bị decay
    for _ in range(6):
        agent.reply("u", "a", "Hôm nay trời đẹp.")
    assert "rust" in ask(agent, "u", "fresh", "Mình quan tâm gì?")
