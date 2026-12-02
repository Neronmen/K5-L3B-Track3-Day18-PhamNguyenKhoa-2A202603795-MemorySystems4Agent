from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from typing import Any

from config import LabConfig, load_config
from memory_store import (
    DEFAULT_CONFIDENCE,
    apply_updates,
    book_to_facts,
    build_offline_answer,
    estimate_tokens,
    extract_profile_updates,
)
from model_provider import build_chat_model, input_tokens_from_usage, message_text

LIVE_SYSTEM_PROMPT = (
    "Bạn là trợ lý AI. Trả lời ngắn gọn bằng tiếng Việt, chỉ dựa trên cuộc hội thoại được cung cấp. "
    "Nếu chưa có thông tin thì nói là chưa biết. Khi fact mâu thuẫn, ưu tiên thông tin mới nhất."
)


def invoke_live(model, messages, retries: int = 6):
    """Gọi model live với throttle (LIVE_MIN_INTERVAL_SECONDS) và retry khi bị rate limit / lỗi tạm thời."""

    pause = float(os.getenv("LIVE_MIN_INTERVAL_SECONDS", "0") or 0)
    for attempt in range(retries):
        try:
            if pause:
                time.sleep(pause)
            return model.invoke(messages)
        except Exception:  # lỗi provider đa dạng: thử lại rồi báo lỗi gốc
            if attempt == retries - 1:
                raise
            time.sleep(min(60.0, 5.0 * (2 ** attempt)))
    raise RuntimeError("unreachable")


@dataclass
class SessionState:
    messages: list[dict[str, str]] = field(default_factory=list)
    token_usage: int = 0
    prompt_tokens_processed: int = 0


class BaselineAgent:
    """Agent A: chỉ có within-session memory, không có `User.md`, quên fact ở thread mới."""

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.sessions: dict[str, SessionState] = {}
        # Fact chỉ sống trong từng thread (within-session memory), không bao giờ ghi ra file.
        self._session_books: dict[str, dict] = {}

        # Bonus B3: chỉ bật live khi config cho phép và không bị ép offline.
        self.langchain_agent = None
        if not force_offline and self.config.live_mode:
            self.langchain_agent = self._maybe_build_langchain_agent()

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Trả về response và số đếm token.

        Return contract (dùng chung cho benchmark và chấm tự động):
        - trả về `dict` có ít nhất key `"response"` (str): câu trả lời của agent
        - có thể thêm key khác, ví dụ `"prompt_tokens"`, `"mode"`
        """

        if self.langchain_agent is not None:
            return self._reply_live(thread_id, message)
        return self._reply_offline(thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        session = self.sessions.get(thread_id)
        return session.token_usage if session else 0

    def prompt_token_usage(self, thread_id: str) -> int:
        session = self.sessions.get(thread_id)
        return session.prompt_tokens_processed if session else 0

    def compaction_count(self, thread_id: str) -> int:
        # Baseline has no compact memory.
        return 0

    def memory_file_size(self, user_id: str) -> int:
        # Baseline has no persistent memory file, so memory growth is always 0.
        return 0

    def _reply_offline(self, thread_id: str, message: str) -> dict[str, Any]:
        """Hành vi offline xác định; fact chỉ lấy từ chính thread này, không từ thread khác."""

        session = self.sessions.setdefault(thread_id, SessionState())
        session.messages.append({"role": "user", "content": message})
        book = self._session_books.setdefault(thread_id, {})
        apply_updates(book, extract_profile_updates(message, DEFAULT_CONFIDENCE))

        # Prompt = toàn bộ lịch sử của thread (đã gồm message hiện tại đúng một lần).
        prompt_tokens = sum(estimate_tokens(m["content"]) for m in session.messages)
        response = build_offline_answer(book_to_facts(book), message)
        session.messages.append({"role": "assistant", "content": response})

        session.token_usage += estimate_tokens(message) + estimate_tokens(response)
        session.prompt_tokens_processed += prompt_tokens
        return {"response": response, "prompt_tokens": prompt_tokens, "mode": "offline"}

    def _reply_live(self, thread_id: str, message: str) -> dict[str, Any]:
        """B3: model live trả lời chỉ dựa trên lịch sử của chính thread này (vẫn không có persistent memory)."""

        from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

        session = self.sessions.setdefault(thread_id, SessionState())
        session.messages.append({"role": "user", "content": message})
        history = [
            HumanMessage(content=m["content"]) if m["role"] == "user" else AIMessage(content=m["content"])
            for m in session.messages
        ]
        result = invoke_live(self.langchain_agent, [SystemMessage(content=LIVE_SYSTEM_PROMPT), *history])
        response = message_text(result).strip()
        estimated = estimate_tokens(LIVE_SYSTEM_PROMPT) + sum(estimate_tokens(m["content"]) for m in session.messages)
        reported = input_tokens_from_usage([result])
        prompt_tokens = reported if reported is not None else estimated
        session.messages.append({"role": "assistant", "content": response})
        session.token_usage += estimate_tokens(message) + estimate_tokens(response)
        session.prompt_tokens_processed += prompt_tokens
        return {"response": response, "prompt_tokens": prompt_tokens, "mode": "live"}

    def _maybe_build_langchain_agent(self):
        """B3: chat model của provider đã cấu hình (Gemini/OpenAI/...) qua `build_chat_model`."""

        return build_chat_model(self.config.model)
