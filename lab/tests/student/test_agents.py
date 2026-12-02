from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config
from memory_store import CompactMemoryManager, UserProfileStore, estimate_tokens


def make_config(tmp_path: Path):
    """Config cô lập: state nằm trong tmp_path, ngưỡng compact nhỏ để compact xảy ra nhanh."""

    config = load_config(tmp_path)
    return replace(
        config,
        state_dir=tmp_path / "state",
        compact_threshold_tokens=80,
        compact_keep_messages=2,
    )


def test_user_markdown_read_write_edit(tmp_path: Path) -> None:
    store = UserProfileStore(tmp_path / "profiles")
    assert store.read_text("alice") == ""  # chưa có file
    path = store.write_text("alice", "Nơi ở: Huế\nNghề: backend")
    store.write_text("bob", "Nơi ở: Nha Trang")
    assert path.exists() and path.name == "User.md"

    assert store.edit_text("alice", "Huế", "Đà Lạt") is True
    assert store.read_text("alice") == "Nơi ở: Đà Lạt\nNghề: backend"
    assert store.edit_text("alice", "không có chuỗi này", "x") is False
    assert store.read_text("alice") == "Nơi ở: Đà Lạt\nNghề: backend"  # không đổi khi edit thất bại

    # user khác không bị ảnh hưởng; đọc lại bằng store mới vẫn thấy dữ liệu
    assert UserProfileStore(tmp_path / "profiles").read_text("bob") == "Nơi ở: Nha Trang"
    assert store.file_size("alice") == len("Nơi ở: Đà Lạt\nNghề: backend".encode("utf-8"))

    # id độc hại không được thoát khỏi thư mục profile
    for bad in ("../escape", "..\\escape", "C:/escape"):
        try:
            resolved = store.path_for(bad)
        except ValueError:
            continue
        assert resolved.resolve().is_relative_to((tmp_path / "profiles").resolve())
    assert not (tmp_path / "escape").exists()


def test_compact_trigger(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    manager = CompactMemoryManager(config.compact_threshold_tokens, config.compact_keep_messages)
    manager.append("t1", "user", "Mình tên là Ngọc An.")
    recent = ["Bối cảnh kỹ thuật dài để ép compact. " * 8 + str(i) for i in range(6)]
    for text in recent:
        manager.append("t1", "user", text)

    ctx = manager.context("t1")
    assert ctx["compactions"] >= 2 and manager.compaction_count("t1") == ctx["compactions"]
    assert ctx["messages"] == [{"role": "user", "content": t} for t in recent[-2:]]  # đúng recent, đúng thứ tự
    assert "ngọc an" in str(ctx["summary"]).casefold()  # fact cũ sống sót qua nhiều lần nén

    # thread khác không dùng chung message/counter
    manager.append("t2", "user", "độc lập")
    assert manager.compaction_count("t2") == 0
    assert manager.context("t2")["messages"] == [{"role": "user", "content": "độc lập"}]


def test_cross_session_recall(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    advanced = AdvancedAgent(config, force_offline=True)
    baseline = BaselineAgent(config, force_offline=True)
    teach = "Mình tên là Minh Thư. Mình đang sống ở Cần Thơ."
    advanced.reply("u", "old", teach)
    baseline.reply("u", "old", teach)
    assert advanced.memory_file_size("u") > 0

    restarted = AdvancedAgent(config, force_offline=True)  # instance mới, cùng state_dir
    answer = restarted.reply("u", "new", "Tên mình và nơi mình đang sống là gì?")["response"].casefold()
    assert "minh thư" in answer and "cần thơ" in answer

    # Baseline: nhớ trong thread cũ, quên ở thread mới, không tạo User.md
    assert "minh thư" in baseline.reply("u", "old", "Mình tên gì?")["response"].casefold()
    assert "minh thư" not in baseline.reply("u", "new", "Mình tên gì?")["response"].casefold()
    assert baseline.memory_file_size("u") == 0
    assert len(list((tmp_path / "state").rglob("User.md"))) == 1  # chỉ Advanced tạo hồ sơ


def test_compact_reduces_prompt_load_on_long_thread(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    baseline = BaselineAgent(config, force_offline=True)
    advanced = AdvancedAgent(config, force_offline=True)
    for i in range(30):
        text = "Tin kỹ thuật dài về hệ thống phần mềm phân tán. " * 8 + str(i)
        baseline.reply("reader", "long", text)
        advanced.reply("reader", "long", text)

    assert advanced.compaction_count("long") > 0 and baseline.compaction_count("long") == 0
    assert 0 < advanced.prompt_token_usage("long") < baseline.prompt_token_usage("long")
    # prompt một lượt của Advanced bị chặn; của Baseline lớn dần theo lịch sử
    ratio = advanced.prompt_token_usage("long") / baseline.prompt_token_usage("long")
    assert ratio < 0.5, f"compact should cut prompt load at least in half, got ratio={ratio:.2f}"
    assert advanced.token_usage("long") > 0 and estimate_tokens("x") == 1
