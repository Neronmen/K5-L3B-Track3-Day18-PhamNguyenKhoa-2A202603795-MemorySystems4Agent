from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from config import LabConfig, load_config
from memory_store import (
    CompactMemoryManager,
    UserProfileStore,
    build_offline_answer,
    estimate_tokens,
    extract_profile_candidates,
)
from model_provider import build_chat_model


@dataclass
class AgentContext:
    user_id: str
    memory_path: str


class AdvancedAgent:
    """Agent B: within-session memory + `User.md` bền vững + compact memory cho thread dài."""

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.profile_store = UserProfileStore(self.config.state_dir / "profiles")
        self.compact_memory = CompactMemoryManager(
            threshold_tokens=self.config.compact_threshold_tokens,
            keep_messages=self.config.compact_keep_messages,
        )
        self.thread_tokens: dict[str, int] = {}
        self.thread_prompt_tokens: dict[str, int] = {}
        # Khoá compact là `user::thread` để hai user dùng cùng tên thread không lẫn lịch sử.
        self._thread_keys: dict[str, set[str]] = {}
        # Bonus B2 (tắt mặc định): quên mối quan tâm chỉ nhắc 1 lần sau N lượt im lặng.
        self.decay_max_idle_turns: int | None = None

        # (Tuỳ chọn, bonus) bật live mode khi config cho phép, ví dụ:
        # if not force_offline and self.config.live_mode:
        #     self.langchain_agent = self._maybe_build_langchain_agent()
        self.langchain_agent = None

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Đường offline xác định (live mode là bonus B3, không làm).

        Return contract (dùng chung cho benchmark và chấm tự động):
        - trả về `dict` có ít nhất key `"response"` (str): câu trả lời của agent
        - có thể thêm key khác, ví dụ `"prompt_tokens"`, `"mode"`
        """

        return self._reply_offline(user_id, thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        return self.thread_tokens.get(thread_id, 0)

    def prompt_token_usage(self, thread_id: str) -> int:
        return self.thread_prompt_tokens.get(thread_id, 0)

    def memory_file_size(self, user_id: str) -> int:
        return self.profile_store.file_size(user_id)

    def compaction_count(self, thread_id: str) -> int:
        return sum(self.compact_memory.compaction_count(key) for key in self._thread_keys.get(thread_id, ()))

    def _key(self, user_id: str, thread_id: str) -> str:
        key = f"{user_id}::{thread_id}"
        self._thread_keys.setdefault(thread_id, set()).add(key)
        return key

    def _reply_offline(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Trích fact → ghi User.md → append user → đo prompt → trả lời → append assistant → cộng counter."""

        key = self._key(user_id, thread_id)
        turn = 0
        if self.decay_max_idle_turns is not None:
            turn = self.profile_store.bump_turn(user_id)

        # Chỉ ghi fact có độ tin cậy >= ngưỡng (B1) vào User.md.
        updates: dict[str, str] = {}
        for fld, value, conf in extract_profile_candidates(message):
            if conf < self.config.confidence_threshold:
                continue
            if fld in ("interests", "response_style") and fld in updates:
                updates[fld] = f"{updates[fld]}; {value}"
            else:
                updates[fld] = value
        self.profile_store.upsert_facts(user_id, updates, turn)
        if self.decay_max_idle_turns is not None:
            self.profile_store.decay(user_id, self.decay_max_idle_turns)

        # Append user rồi đo prompt: profile + summary + recent (message hiện tại nằm trong recent).
        self.compact_memory.append(key, "user", message)
        prompt_tokens = self._estimate_prompt_context_tokens(user_id, thread_id)

        # Trả lời từ User.md trên đĩa, append assistant, cộng counter.
        response = self._offline_response(user_id, thread_id, message)
        self.compact_memory.append(key, "assistant", response)
        self.thread_tokens[thread_id] = (
            self.thread_tokens.get(thread_id, 0) + estimate_tokens(message) + estimate_tokens(response)
        )
        self.thread_prompt_tokens[thread_id] = self.thread_prompt_tokens.get(thread_id, 0) + prompt_tokens
        return {"response": response, "prompt_tokens": prompt_tokens, "mode": "offline"}

    def _estimate_prompt_context_tokens(self, user_id: str, thread_id: str) -> int:
        """Context của một lượt = User.md + summary + các message recent còn giữ."""

        context = self.compact_memory.context(self._key(user_id, thread_id))
        return (
            estimate_tokens(self.profile_store.read_text(user_id))
            + estimate_tokens(str(context["summary"]))
            + sum(estimate_tokens(m["content"]) for m in context["messages"])  # type: ignore[union-attr]
        )

    def _offline_response(self, user_id: str, thread_id: str, message: str) -> str:
        """Trả lời xác định từ hồ sơ trên đĩa (không dùng dict RAM nên sống sót qua instance mới)."""

        return build_offline_answer(self.profile_store.read_facts(user_id), message)

    def _maybe_build_langchain_agent(self):
        """TUỲ CHỌN (bonus live mode) — không thực hiện trong bài này (B3 không làm)."""

        raise NotImplementedError
