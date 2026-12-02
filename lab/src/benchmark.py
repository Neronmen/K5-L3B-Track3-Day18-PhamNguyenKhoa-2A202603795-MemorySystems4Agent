from __future__ import annotations

import json
import os
import sys
import tempfile
import unicodedata
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from tabulate import tabulate

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config
from memory_store import estimate_tokens


@dataclass
class BenchmarkRow:
    agent_name: str
    agent_tokens_only: int
    prompt_tokens_processed: int
    recall_score: float
    response_quality: float
    memory_growth_bytes: int
    compactions: int


def load_conversations(path: Path) -> list[dict[str, Any]]:
    """Đọc conversations từ JSON (UTF-8)."""

    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError(f"{path} must contain a JSON list of conversations")
    return data


def _norm(text: str) -> str:
    return unicodedata.normalize("NFC", text).casefold()


def recall_points(answer: str, expected: list[str]) -> float:
    """1 nếu có đủ mọi chuỗi kỳ vọng, 0.5 nếu có một phần, 0 nếu không có / expected rỗng.

    So khớp sau khi chuẩn hoá Unicode NFC và casefold.
    """

    if not expected:
        return 0.0
    haystack = _norm(answer)
    found = sum(1 for item in expected if _norm(item) in haystack)
    if found == len(expected):
        return 1.0
    return 0.5 if found else 0.0


_UNCERTAIN = ("chưa có thông tin", "không biết", "không rõ", "chưa biết")


def heuristic_quality(answer: str, expected: list[str]) -> float:
    """Quality 0–5 (heuristic offline, KHÔNG phải đánh giá ngữ nghĩa của LLM thật).

    quality = 3 * (tỉ lệ chuỗi kỳ vọng xuất hiện)
            + 1 * [0 < tokens(answer) <= 120]      (ngắn gọn, đúng style mong muốn)
            + 1 * [answer không rỗng và không chứa cụm "chưa có thông tin"/"không biết"]
    """

    haystack = _norm(answer or "")
    coverage = (sum(1 for item in expected if _norm(item) in haystack) / len(expected)) if expected else 0.0
    concise = 1.0 if 0 < estimate_tokens(answer or "") <= 120 else 0.0
    confident = 1.0 if haystack.strip() and not any(cue in haystack for cue in _UNCERTAIN) else 0.0
    return round(max(0.0, min(5.0, 3 * coverage + concise + confident)), 2)


def run_agent_benchmark(agent_name: str, agent, conversations: list[dict[str, Any]], config) -> BenchmarkRow:
    """Chạy một agent qua mọi conversation theo giao thức thống nhất.

    Mỗi conversation: nạp `turns` vào một training thread, rồi hỏi từng câu recall trong MỘT THREAD MỚI
    riêng. Token/prompt/compaction cộng cả training lẫn recall thread. `expected_contains` chỉ đi vào
    hàm chấm, không bao giờ đến agent.
    """

    users = sorted({c["user_id"] for c in conversations})
    size_before = {u: agent.memory_file_size(u) for u in users}
    thread_ids: list[str] = []
    recall_scores: list[float] = []
    quality_scores: list[float] = []

    for conv in conversations:
        user_id = conv["user_id"]
        train_thread = f"{conv['id']}::train"
        thread_ids.append(train_thread)
        for turn in conv["turns"]:
            agent.reply(user_id, train_thread, turn)
        for index, item in enumerate(conv.get("recall_questions", [])):
            recall_thread = f"{conv['id']}::recall::{index}"
            thread_ids.append(recall_thread)
            answer = agent.reply(user_id, recall_thread, item["question"])["response"]
            recall_scores.append(recall_points(answer, item["expected_contains"]))
            quality_scores.append(heuristic_quality(answer, item["expected_contains"]))

    growth = sum(agent.memory_file_size(u) - size_before[u] for u in users)
    return BenchmarkRow(
        agent_name=agent_name,
        agent_tokens_only=sum(agent.token_usage(t) for t in thread_ids),
        prompt_tokens_processed=sum(agent.prompt_token_usage(t) for t in thread_ids),
        recall_score=round(sum(recall_scores) / len(recall_scores), 3) if recall_scores else 0.0,
        response_quality=round(sum(quality_scores) / len(quality_scores), 2) if quality_scores else 0.0,
        memory_growth_bytes=growth,
        compactions=sum(agent.compaction_count(t) for t in thread_ids),
    )


def format_rows(rows: list[BenchmarkRow]) -> str:
    """Bảng markdown với đủ sáu chỉ số."""

    headers = [
        "Agent",
        "Agent tokens only",
        "Prompt tokens processed",
        "Cross-session recall",
        "Response quality",
        "Memory growth (bytes)",
        "Compactions",
    ]
    body = [
        [
            r.agent_name,
            r.agent_tokens_only,
            r.prompt_tokens_processed,
            f"{r.recall_score:.3f}",
            f"{r.response_quality:.2f}",
            r.memory_growth_bytes,
            r.compactions,
        ]
        for r in rows
    ]
    return tabulate(body, headers=headers, tablefmt="github")


def _run_suite(config, conversations: list[dict[str, Any]]) -> list[BenchmarkRow]:
    """Mỗi agent có thư mục state tạm riêng; xong là tự dọn."""

    rows = []
    for name, cls in (("Baseline", BaselineAgent), ("Advanced", AdvancedAgent)):
        with tempfile.TemporaryDirectory(prefix="memlab-") as tmp:
            suite_config = replace(config, state_dir=Path(tmp))
            agent = cls(suite_config, force_offline=True)
            rows.append(run_agent_benchmark(name, agent, conversations, suite_config))
    return rows


def _stats(conversations: list[dict[str, Any]]) -> str:
    turns = sum(len(c["turns"]) for c in conversations)
    questions = sum(len(c.get("recall_questions", [])) for c in conversations)
    return f"{len(conversations)} conversation / {turns} lượt / {questions} câu recall"


def _bonus_comparison(config) -> str:
    """Đối chứng bonus B1 (confidence threshold) và B2 (memory decay), mỗi ca dùng state tạm riêng."""

    lines = ["## Bonus — đối chứng B1 / B2", ""]

    # B1: câu rào đón ("hình như ...") có confidence 0.4. Ngưỡng 0.7 loại, ngưỡng 0.3 ghi vào User.md.
    rows = []
    for threshold in (0.3, 0.7):
        with tempfile.TemporaryDirectory(prefix="memlab-b1-") as tmp:
            cfg = replace(config, state_dir=Path(tmp), confidence_threshold=threshold)
            agent = AdvancedAgent(cfg, force_offline=True)
            agent.reply("u", "t1", "Mình tên là Lan Anh. Mình ở Huế.")
            agent.reply("u", "t1", "Hình như mình đang sống ở Hà Nội thì phải.")
            answer = agent.reply("u", "t2", "Hiện tại mình đang ở đâu?")["response"]
            rows.append([threshold, answer.replace("\n", " "), agent.memory_file_size("u")])
    lines.append("B1 — Confidence threshold (câu rào đón có confidence 0.4):")
    lines.append("")
    lines.append(tabulate(rows, headers=["Threshold", "Trả lời nơi ở hiện tại", "User.md (bytes)"], tablefmt="github"))
    lines.append("")

    # B2: mối quan tâm chỉ nhắc 1 lần bị quên sau N lượt; fact cốt lõi (tên) không decay.
    rows = []
    for idle in (None, 3):
        with tempfile.TemporaryDirectory(prefix="memlab-b2-") as tmp:
            cfg = replace(config, state_dir=Path(tmp))
            agent = AdvancedAgent(cfg, force_offline=True)
            agent.decay_max_idle_turns = idle
            agent.reply("u", "t1", "Mình tên là Lan Anh. Mình thích Rust.")
            for _ in range(6):
                agent.reply("u", "t1", "Hôm nay trời đẹp.")
            answer = agent.reply("u", "t2", "Nhắc lại tên và mối quan tâm của mình.")["response"]
            rows.append(["tắt" if idle is None else f"bật (idle>{idle} lượt)", answer.replace("\n", " "), agent.memory_file_size("u")])
    lines.append("B2 — Memory decay (mối quan tâm 'Rust' chỉ nhắc 1 lần, sau đó 6 lượt không liên quan):")
    lines.append("")
    lines.append(tabulate(rows, headers=["Decay", "Trả lời", "User.md (bytes)"], tablefmt="github"))
    return "\n".join(lines)


def live_main(standard_conversations: int = 2) -> None:
    """B3: so sánh offline và live (provider trong .env) trên cùng tập hội thoại nhỏ (tiết kiệm quota).

    Chỉ in provider/model và số liệu; không bao giờ in API key. Cần `.env` với LLM_PROVIDER, LLM_MODEL, key.
    """

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    root = Path(__file__).resolve().parents[2]
    os.environ.pop("LAB_FORCE_OFFLINE", None)
    os.environ.setdefault("LIVE_MIN_INTERVAL_SECONDS", "4")
    config = load_config(root)
    if not config.live_mode:
        raise SystemExit("Live mode chưa bật: đặt LLM_PROVIDER, LLM_MODEL và API key trong .env (xem lab/config/env.example).")
    print(f"# Live vs Offline — provider={config.model.provider}, model={config.model.model_name}")
    print(f"(throttle {os.environ['LIVE_MIN_INTERVAL_SECONDS']}s/lượt; prompt tokens live = số token provider báo về khi có)\n")
    stress = load_conversations(root / "lab/raw-data/advanced_long_context.json")
    standard = load_conversations(root / "lab/raw-data/conversations.json")[:standard_conversations]
    for title, conversations in (
        (f"Standard (chỉ {len(standard)} conversation đầu)", standard),
        ("Long-Context Stress", stress),
    ):
        print(f"## {title}: {_stats(conversations)}\n")
        rows = []
        for mode in ("offline", "live"):
            for name, cls in (("Baseline", BaselineAgent), ("Advanced", AdvancedAgent)):
                with tempfile.TemporaryDirectory(prefix="memlab-live-") as tmp:
                    cfg = replace(config, state_dir=Path(tmp))
                    agent = cls(cfg, force_offline=(mode == "offline"))
                    row = run_agent_benchmark(f"{name} ({mode})", agent, conversations, cfg)
                    rows.append(row)
        print(format_rows(rows))
        print()
    print("Lưu ý: live phụ thuộc model/quota; quality là heuristic so khớp chuỗi; chi phí xem phần báo cáo.")


def main() -> None:
    """Chạy hai suite (Standard, Long-Context Stress) cho Baseline và Advanced, in hai bảng."""

    if "--live" in sys.argv:
        live_main()
        return
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    root = Path(__file__).resolve().parents[2]
    config = load_config(root)
    suites = (
        ("Standard", root / "lab/raw-data/conversations.json"),
        ("Long-Context Stress", root / "lab/raw-data/advanced_long_context.json"),
    )
    print("# Benchmark — Baseline vs Advanced (offline, state tạm sạch cho từng suite)")
    for title, path in suites:
        conversations = load_conversations(path)
        rows = _run_suite(config, conversations)
        print(f"\n## {title}: {_stats(conversations)}\n")
        print(format_rows(rows))

    print("\nCông thức:")
    print("- Recall: NFC + casefold; đủ mọi chuỗi kỳ vọng = 1, một phần = 0.5, không có = 0; trung bình theo câu recall.")
    print("- Quality (0-5) = 3*tỉ lệ chuỗi kỳ vọng có mặt + 1*[0<token<=120] + 1*[không chứa 'chưa có thông tin'/'không biết'].")
    print("- Token ước lượng = ceil(ký tự/4) cho cả hai agent; tính cả training lẫn recall thread.")
    print("\n" + _bonus_comparison(config))


if __name__ == "__main__":
    main()
