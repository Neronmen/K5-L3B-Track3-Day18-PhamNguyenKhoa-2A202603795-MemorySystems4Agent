from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass, field
from pathlib import Path

from vi_text import find_known_locations, normalize_text, split_sentences

# Schema gợi ý (CHO SẴN): các field mà câu hỏi recall trong `lab/raw-data/` cần tới.
# Không bắt buộc lưu đúng dạng key-value này (lưu câu khẳng định nguyên văn rồi truy xuất
# theo từ khoá cũng được); tách fact thành field có cấu trúc là hướng bonus "Entity extraction".
PROFILE_FIELDS = {
    "name": "Tên",
    "location": "Nơi ở hiện tại",
    "profession": "Nghề nghiệp hiện tại",
    "response_style": "Style trả lời mong muốn",
    "interests": "Mối quan tâm kỹ thuật",
    "favorite_drink": "Đồ uống yêu thích",
    "favorite_food": "Món ăn yêu thích",
    "pet": "Thú cưng",
}

# Field đơn trị: giá trị mới thay giá trị cũ (correction). Field đa trị: hợp nhất, có giới hạn.
SINGLE_FIELDS = ("name", "location", "profession", "favorite_drink", "favorite_food", "pet")
MULTI_FIELDS = ("interests", "response_style")
MAX_MULTI_ITEMS = {"interests": 12, "response_style": 8}
DEFAULT_CONFIDENCE = 0.7


# ---------------------------------------------------------------------------
# CP1 — estimator dùng chung cho Baseline, Advanced và benchmark
# ---------------------------------------------------------------------------


def estimate_tokens(text: str) -> int:
    """Ước lượng token: ~4 ký tự/token. Chuỗi rỗng hoặc chỉ có khoảng trắng → 0."""

    stripped = (text or "").strip()
    if not stripped:
        return 0
    return max(1, math.ceil(len(stripped) / 4))


# ---------------------------------------------------------------------------
# Mô hình fact trong bộ nhớ: field -> list[[value, seen, turn]]
# ---------------------------------------------------------------------------

Book = dict[str, list[list]]

_HEADER = "# User Profile"
_TURN_RE = re.compile(r"<!-- turn=(\d+) -->")
_LINE_RE = re.compile(r"^- (\w+): (.*)$")
_ITEM_RE = re.compile(r"^(.*?)(?: \{s=(\d+),t=(\d+)\})?$")


def _clean_value(value: str) -> str:
    value = normalize_text(value).strip(" .,;:!\"'")
    return value.replace("|", "/").replace("{", "(").replace("}", ")")


def _same(a: str, b: str) -> bool:
    return normalize_text(a).casefold() == normalize_text(b).casefold()


def apply_updates(book: Book, updates: dict[str, str], turn: int = 0) -> bool:
    """Áp dụng fact mới vào `book`. Trả True nếu có thay đổi nội dung."""

    changed = False
    for fld, raw in updates.items():
        if fld not in PROFILE_FIELDS:
            continue
        values = [_clean_value(v) for v in raw.split("; ")] if fld in MULTI_FIELDS else [_clean_value(raw)]
        values = [v for v in values if v]
        items = book.setdefault(fld, [])
        for value in values:
            existing = next((it for it in items if _same(it[0], value)), None)
            if existing is not None:
                existing[1] += 1
                existing[2] = max(existing[2], turn)
                changed = True
                continue
            if fld in SINGLE_FIELDS:
                items[:] = [[value, 1, turn]]  # correction: thay thế fact cũ
            else:
                if fld == "response_style":
                    if re.fullmatch(r"\d+ bullet", value):
                        items[:] = [it for it in items if it[0] != "bullet"]
                    elif value == "bullet" and any(re.fullmatch(r"\d+ bullet", it[0]) for it in items):
                        continue
                items.append([value, 1, turn])
                limit = MAX_MULTI_ITEMS[fld]
                while len(items) > limit:
                    # bỏ mục ít được nhắc nhất, cũ nhất
                    victim = min(range(len(items)), key=lambda i: (items[i][1], items[i][2], i))
                    del items[victim]
            changed = True
        if not items:
            book.pop(fld, None)
    return changed


def book_to_facts(book: Book) -> dict[str, str]:
    """Chuyển book thành dict chuỗi thuần (không metadata)."""

    facts: dict[str, str] = {}
    for fld, items in book.items():
        if not items:
            continue
        if fld == "interests":
            ordered = sorted(enumerate(items), key=lambda p: (-p[1][1], p[0]))
            facts[fld] = ", ".join(it[0] for _, it in ordered)
        elif fld == "response_style":
            facts[fld] = ", ".join(it[0] for it in items)
        else:
            facts[fld] = items[-1][0]
    return facts


def apply_decay(book: Book, current_turn: int, max_idle_turns: int) -> list[str]:
    """B2: quên mối quan tâm chỉ được nhắc 1 lần và đã im lặng quá `max_idle_turns` lượt.

    Fact cốt lõi (tên, nơi ở, nghề, style...) không bao giờ decay.
    """

    removed: list[str] = []
    items = book.get("interests", [])
    keep = []
    for it in items:
        if it[1] <= 1 and current_turn - it[2] > max_idle_turns:
            removed.append(it[0])
        else:
            keep.append(it)
    if removed:
        book["interests"] = keep
        if not keep:
            book.pop("interests", None)
    return removed


@dataclass
class Profile:
    book: Book = field(default_factory=dict)
    extras: list[str] = field(default_factory=list)
    turn: int = 0


def parse_profile(text: str) -> Profile:
    profile = Profile()
    for raw in (text or "").splitlines():
        line = raw.rstrip()
        if not line.strip() or line.strip() == _HEADER:
            continue
        turn_match = _TURN_RE.fullmatch(line.strip())
        if turn_match:
            profile.turn = int(turn_match.group(1))
            continue
        match = _LINE_RE.match(line)
        if match and match.group(1) in PROFILE_FIELDS:
            items = []
            for piece in match.group(2).split(" | "):
                m = _ITEM_RE.match(piece)
                value, seen, turn = m.group(1), int(m.group(2) or 1), int(m.group(3) or 0)
                if value:
                    items.append([value, seen, turn])
            if items:
                profile.book[match.group(1)] = items
            continue
        profile.extras.append(line)
    return profile


def render_profile(profile: Profile) -> str:
    lines = [_HEADER, ""]
    for fld in PROFILE_FIELDS:
        items = profile.book.get(fld)
        if not items:
            continue
        pieces = []
        for value, seen, turn in items:
            pieces.append(value if seen <= 1 and turn == 0 else f"{value} {{s={seen},t={turn}}}")
        lines.append(f"- {fld}: {' | '.join(pieces)}")
    if profile.turn > 0:
        lines.append(f"<!-- turn={profile.turn} -->")
    lines.extend(profile.extras)
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# CP1 — UserProfileStore
# ---------------------------------------------------------------------------

_SAFE_ID = re.compile(r"^[\w.-]{1,64}$")
_RESERVED_NAMES = {"con", "prn", "aux", "nul", *(f"com{i}" for i in range(1, 10)), *(f"lpt{i}" for i in range(1, 10))}


@dataclass
class UserProfileStore:
    """Persistent storage for `User.md` (mỗi user một file riêng dưới `root_dir`)."""

    root_dir: Path

    def path_for(self, user_id: str) -> Path:
        uid = user_id if isinstance(user_id, str) else ""
        if not _SAFE_ID.fullmatch(uid) or uid.startswith(".") or ".." in uid or uid.lower() in _RESERVED_NAMES:
            raise ValueError(f"Unsafe user id: {user_id!r}")
        dirname = uid
        if uid != uid.lower():
            # Windows không phân biệt hoa/thường: thêm hash để 'A' và 'a' không dùng chung file.
            dirname = f"{uid.lower()}-{hashlib.sha1(uid.encode('utf-8')).hexdigest()[:8]}"
        root = Path(self.root_dir).resolve()
        path = (root / dirname / "User.md").resolve()
        if not path.is_relative_to(root):
            raise ValueError(f"Unsafe user id: {user_id!r}")
        return path

    def read_text(self, user_id: str) -> str:
        path = self.path_for(user_id)
        if not path.exists():
            return ""
        return path.read_bytes().decode("utf-8", errors="replace")

    def write_text(self, user_id: str, content: str) -> Path:
        path = self.path_for(user_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content.encode("utf-8"))  # bytes: không đổi \n thành \r\n trên Windows
        return path

    def edit_text(self, user_id: str, search_text: str, replacement: str) -> bool:
        text = self.read_text(user_id)
        if not search_text or search_text not in text:
            return False
        self.write_text(user_id, text.replace(search_text, replacement, 1))
        return True

    def file_size(self, user_id: str) -> int:
        path = self.path_for(user_id)
        return path.stat().st_size if path.exists() else 0

    # -- helper có cấu trúc ------------------------------------------------

    def load(self, user_id: str) -> Profile:
        return parse_profile(self.read_text(user_id))

    def save(self, user_id: str, profile: Profile) -> Path:
        return self.write_text(user_id, render_profile(profile))

    def read_facts(self, user_id: str) -> dict[str, str]:
        return book_to_facts(self.load(user_id).book)

    def upsert_facts(self, user_id: str, updates: dict[str, str], turn: int = 0) -> bool:
        """Ghi fact vào User.md; chỉ ghi file khi có gì đó thay đổi."""

        if not updates:
            return False
        profile = self.load(user_id)
        changed = apply_updates(profile.book, updates, turn)
        if changed:
            self.save(user_id, profile)
        return changed

    def bump_turn(self, user_id: str) -> int:
        profile = self.load(user_id)
        profile.turn += 1
        self.save(user_id, profile)
        return profile.turn

    def decay(self, user_id: str, max_idle_turns: int) -> list[str]:
        profile = self.load(user_id)
        removed = apply_decay(profile.book, profile.turn, max_idle_turns)
        if removed:
            self.save(user_id, profile)
        return removed


# ---------------------------------------------------------------------------
# CP1 — trích fact từ câu nói của người dùng
# ---------------------------------------------------------------------------

_QUESTION_RE = re.compile(
    r"(?:\b(?:ở|là|tên|nghề|làm|nuôi|thích|uống|ăn|con) gì\b|\blà ai\b|\bở đâu\b|\bnhư thế nào\b|"
    r"\bthế nào\b|\bphải không\b|\bđúng không\b|\bđược không\b|\bkhông nhỉ\b|\bchưa nhỉ\b|\bkhông[.!]?$)",
    re.I,
)
_QUESTION_START_RE = re.compile(r"^(?:bạn có biết|cho mình hỏi|cho tôi hỏi|tóm tắt|hãy nhắc|nhắc lại)\b", re.I)
_NEG_RE = re.compile(
    r"không còn|không phải|không sống|không ở|không làm|\bchưa\b|\bđừng\b|lúc đầu|trước đó|trước kia|"
    r"ví dụ cũ|chỉ là|đùa|họp|công tác|du lịch|bay ra|ghé thăm|thông tin cũ|nghề cũ|nơi cũ",
    re.I,
)
_HEDGE_RE = re.compile(
    r"hình như|có lẽ|chắc là|chắc mình|đang cân nhắc|dự định|có thể sẽ|đang nghĩ|không chắc|nghĩ là", re.I
)
_CLAUSE_SPLIT_RE = re.compile(r"[,;:]|\s+(?:chứ|nhưng|dù|vì|nên|để)\s+", re.I)

_ROLE_WORDS = (
    "engineer|developer|manager|scientist|analyst|designer|architect|researcher|consultant|devops|"
    "tester|teacher|lecturer|student|writer|doctor|accountant"
)
_VI_ROLES = "kỹ sư|giáo viên|bác sĩ|sinh viên|lập trình viên|nhà thiết kế|giảng viên"
_ROLE_RE = re.compile(
    r"(?:\blàm|\blà|chuyển sang|chuyển qua|\bnghề nghiệp|\bnghề)"
    r"(?:\s+(?:hiện tại|của mình|của tôi|thì|vẫn|mới|việc|một|là|sang|qua))*\s+"
    r"((?:[A-Za-z][\w.#+-]*\s+){0,2}(?:" + _ROLE_WORDS + r")\b|(?:" + _VI_ROLES + r")(?:\s+[^\W\d_]+){0,2})",
    re.I,
)
_NAME_RE = re.compile(r"(?:\btên(?: của)?(?: mình| tôi| em| anh| chị)? là|\bgọi mình là|\bgọi tôi là)\s+(.+)", re.I)
_LOC_PREFIX_RE = re.compile(r"(?:\bở|\btại|\bsang|\bvề|\bđến|\btới|\bqua|\bnơi ở(?: hiện tại)?(?: của mình)? là)\s+(?:thành phố\s+|tp\.?\s+)?$", re.I)
_DRINK_EXPLICIT_RE = re.compile(r"\bđồ uống(?: yêu thích)?(?: của mình)?\s+là\s+(.+)", re.I)
_DRINK_VERB_RE = re.compile(
    r"\buống\s+((?:cà phê|trà|bia|nước|sinh tố|sữa|cacao|matcha|rượu)[^,.;]*)", re.I
)
_FOOD_RE = re.compile(r"\bmón(?: ăn)?(?: yêu thích| ruột)(?: của mình)?\s+là\s+(.+)", re.I)
_PET_RE = re.compile(
    r"\bnuôi\s+(?:(?:một|1|hai|2)\s+)?(?:(?:bé|con|chú|em)\s+)?([^\W\d_]+)(?:\s+tên\s+([^\W\d_]+))?", re.I
)
_INTEREST_RE = re.compile(
    r"(?:(?<!yêu )\bthích|\bquan tâm(?: nhiều)?(?: đến| tới| về)?|\bđam mê|\bđang học(?: thêm)?(?: về)?|\bđang tìm hiểu(?: về)?)\s+(.+)",
    re.I,
)
_INTEREST_STOP_RE = re.compile(r"\s+(?:vì|nhưng|chứ|để|khi|nên|nếu|hơn|rồi|nhé|mà|vào|như)\b", re.I)
_INTEREST_BAD_RE = re.compile(
    r"\b(?:này|đó|nó|ấy|kỹ thuật|cách|câu|giải thích|trả lời|trình bày|bullet|ví dụ|mình|bạn|bé|con|nghe|"
    r"cà phê|trà|bia|nước|sinh tố)\b",
    re.I,
)
_STYLE_TOPIC_RE = re.compile(r"trả lời|giải thích|trình bày|\bstyle\b|câu văn", re.I)
_STYLE_VERB_RE = re.compile(r"\bmuốn\b|\bhãy\b|\bthích\b|ưu tiên|\bgiữ\b|\bnên\b|\bmong\b|\bcần\b", re.I)


def _is_question(sentence: str) -> bool:
    s = sentence.strip()
    if s.endswith("?"):
        return True
    if re.match(r"^nếu\b", s, re.I):
        return False
    return bool(_QUESTION_RE.search(s) or _QUESTION_START_RE.search(s) or re.search(r"\bnhắc lại\b", s, re.I))


def _style_traits(sentence: str) -> list[str]:
    traits: list[str] = []
    bullet = re.search(r"(\d+)\s*bullet", sentence, re.I)
    if bullet:
        traits.append(f"{bullet.group(1)} bullet")
    elif re.search(r"\bbullet", sentence, re.I):
        traits.append("bullet")
    if re.search(r"ngắn gọn|\bngắn\b|\bgọn\b|súc tích", sentence, re.I):
        traits.append("ngắn gọn")
    if re.search(r"rõ ý", sentence, re.I):
        traits.append("rõ ý")
    if re.search(r"ví dụ thực tế", sentence, re.I):
        traits.append("ví dụ thực tế")
    if re.search(r"ví dụ thực chiến", sentence, re.I):
        traits.append("ví dụ thực chiến")
    if re.search(r"có cấu trúc", sentence, re.I):
        traits.append("có cấu trúc")
    if re.search(r"trade-?off", sentence, re.I):
        traits.append("trade-off")
    if re.search(r"định lượng", sentence, re.I):
        traits.append("định lượng")
    return traits


def _take_until(text: str, pattern: re.Pattern[str] | None = None) -> str:
    text = re.split(r"[.,;!?]", text, maxsplit=1)[0]
    if pattern is not None:
        text = pattern.split(text, maxsplit=1)[0]
    return text.strip()


def _name_from(rest: str) -> str:
    words: list[str] = []
    for token in re.split(r"[\s,.;!?]+", rest.strip()):
        if token and token[0].isupper() and len(words) < 4:
            words.append(token)
        else:
            break
    return " ".join(words)


def extract_profile_candidates(message: str) -> list[tuple[str, str, float]]:
    """Trả về danh sách (field, value, confidence) theo thứ tự xuất hiện trong message."""

    out: list[tuple[str, str, float]] = []
    for sentence in split_sentences(message):
        if _is_question(sentence):
            continue
        conf = 0.4 if _HEDGE_RE.search(sentence) else 0.9
        hypothetical = bool(re.match(r"^nếu\b", sentence, re.I))

        # -- style: xét ở mức câu vì các trait nằm rải rác theo mệnh đề
        if _STYLE_TOPIC_RE.search(sentence) and _STYLE_VERB_RE.search(sentence) and not re.search(r"\bđừng\b", sentence, re.I):
            traits = _style_traits(sentence)
            if traits:
                out.append(("response_style", "; ".join(traits), conf))

        if hypothetical:
            continue

        # -- mối quan tâm: xét ở mức câu
        for m in _INTEREST_RE.finditer(sentence):
            if sentence[: m.start()].rstrip().lower().endswith("không"):
                continue
            rest = re.split(r"[.!?]", m.group(1), maxsplit=1)[0]
            rest = _INTEREST_STOP_RE.split(rest, maxsplit=1)[0]
            items = []
            for raw in re.split(r",|\s+và\s+|/", rest):
                item = re.sub(r"^(?:cả|thêm|nhiều|việc|về|đến|tới)\s+", "", raw.strip(" .;:"), flags=re.I)
                if 2 <= len(item) <= 40 and len(item.split()) <= 4 and not _INTEREST_BAD_RE.search(item) and not find_known_locations(item):
                    items.append(item)
            if items:
                out.append(("interests", "; ".join(items), conf))
            break

        # -- các fact còn lại: xét theo từng mệnh đề, bỏ mệnh đề phủ định/nhiễu
        for clause in _CLAUSE_SPLIT_RE.split(sentence):
            clause = normalize_text(clause)
            if not clause or _NEG_RE.search(clause):
                continue

            name = _NAME_RE.search(clause)
            if name:
                value = _name_from(name.group(1))
                if value:
                    out.append(("name", value, conf))

            locations = [
                canon
                for canon, pos in find_known_locations(clause)
                if _LOC_PREFIX_RE.search(clause[:pos])
            ]
            if locations:
                out.append(("location", locations[-1], conf))

            role = _ROLE_RE.search(clause)
            if role:
                out.append(("profession", normalize_text(role.group(1)), conf))

            drink = _DRINK_EXPLICIT_RE.search(clause) or _DRINK_VERB_RE.search(clause)
            if drink:
                value = _take_until(drink.group(1), re.compile(r"\s+(?:như|nhưng|và|vì|nhé)\b", re.I))
                if value:
                    out.append(("favorite_drink", value, conf if _DRINK_EXPLICIT_RE.search(clause) else min(conf, 0.8)))

            food = _FOOD_RE.search(clause)
            if food:
                value = _take_until(food.group(1), re.compile(r"\s+(?:như|nhưng|và|vì|nhé)\b", re.I))
                if value:
                    out.append(("favorite_food", value, conf))

            pet = _PET_RE.search(clause)
            if pet and pet.group(1).lower() not in {"gì", "con", "bé"}:
                value = pet.group(1) + (f" tên {pet.group(2)}" if pet.group(2) and pet.group(2)[0].isupper() else "")
                out.append(("pet", value, conf))
    return out


def extract_profile_updates(message: str, min_confidence: float = DEFAULT_CONFIDENCE) -> dict[str, str]:
    """Chuyển câu nói thô thành fact ổn định (chỉ giữ fact có độ tin cậy >= ngưỡng).

    - Bỏ câu hỏi, câu giả định ("Nếu ..."), mệnh đề phủ định/đính chính cũ ("không còn ...").
    - Nhiễu (nơi đi họp, câu đùa) không bao giờ thành fact.
    - Field đơn trị: giá trị đến sau thay giá trị trước (correction); field đa trị được hợp nhất.
    """

    updates: dict[str, str] = {}
    for fld, value, conf in extract_profile_candidates(message):
        if conf < min_confidence:
            continue
        if fld in MULTI_FIELDS:
            merged = updates.get(fld, "")
            updates[fld] = f"{merged}; {value}" if merged else value
        else:
            updates[fld] = value
    return updates


# ---------------------------------------------------------------------------
# CP1 — summary và compact memory
# ---------------------------------------------------------------------------


def _parse_summary(summary: str) -> tuple[dict[str, str], list[str]]:
    facts: dict[str, str] = {}
    notes: list[str] = []
    for line in (summary or "").splitlines():
        if line.startswith("Facts: "):
            for part in line[len("Facts: "):].split(" ; "):
                if "=" in part:
                    key, value = part.split("=", 1)
                    facts[key.strip()] = value.strip()
        elif line.startswith("- "):
            notes.append(line)
    return facts, notes


def merge_summary(previous: str, messages: list[dict[str, str]], max_items: int = 6) -> str:
    """Gộp message cũ vào summary trước đó: fact cũ được kế thừa, fact mới ghi đè, ghi chú bị chặn kích thước."""

    facts, notes = _parse_summary(previous)
    book: Book = {}
    for key, value in facts.items():
        if key in PROFILE_FIELDS:
            apply_updates(book, {key: value})
    for message in messages:
        if message.get("role") == "user":
            apply_updates(book, extract_profile_updates(message.get("content", "")))
            first = (split_sentences(message.get("content", "")) or [""])[0]
            if first:
                notes.append(f"- user: {first[:80]}")
    if not notes and messages and not book:
        first = (split_sentences(messages[0].get("content", "")) or [""])[0]
        notes.append(f"- {messages[0].get('role', 'user')}: {first[:80]}")
    notes = notes[-max_items:]
    lines = []
    merged_facts = book_to_facts(book)
    if merged_facts:
        lines.append("Facts: " + " ; ".join(f"{k}={v}" for k, v in merged_facts.items()))
    lines.extend(notes)
    return "\n".join(lines)


def summarize_messages(messages: list[dict[str, str]], max_items: int = 6) -> str:
    """Summary heuristic: dòng Facts (fact ổn định) + tối đa `max_items` ghi chú ngắn."""

    return merge_summary("", messages, max_items)


@dataclass
class CompactMemoryManager:
    """Compact memory: giữ message gần nhất, nén phần cũ vào summary khi vượt ngưỡng."""

    threshold_tokens: int
    keep_messages: int
    state: dict[str, dict[str, object]] = field(default_factory=dict)

    def _thread(self, thread_id: str) -> dict[str, object]:
        return self.state.setdefault(thread_id, {"messages": [], "summary": "", "compactions": 0})

    def context_tokens(self, thread_id: str) -> int:
        data = self.state.get(thread_id)
        if not data:
            return 0
        return estimate_tokens(str(data["summary"])) + sum(
            estimate_tokens(m["content"]) for m in data["messages"]  # type: ignore[index]
        )

    def append(self, thread_id: str, role: str, content: str) -> None:
        data = self._thread(thread_id)
        messages: list[dict[str, str]] = data["messages"]  # type: ignore[assignment]
        messages.append({"role": role, "content": content})
        keep = max(0, self.keep_messages)
        if len(messages) > keep and self.context_tokens(thread_id) > self.threshold_tokens:
            older = messages[: len(messages) - keep] if keep else list(messages)
            data["summary"] = merge_summary(str(data["summary"]), older)
            data["messages"] = messages[len(messages) - keep:] if keep else []
            data["compactions"] = int(data["compactions"]) + 1  # type: ignore[call-overload]

    def context(self, thread_id: str) -> dict[str, object]:
        data = self.state.get(thread_id)
        if not data:
            return {"messages": [], "summary": "", "compactions": 0}
        return {
            "messages": [dict(m) for m in data["messages"]],  # type: ignore[union-attr]
            "summary": str(data["summary"]),
            "compactions": int(data["compactions"]),  # type: ignore[call-overload]
        }

    def compaction_count(self, thread_id: str) -> int:
        data = self.state.get(thread_id)
        return int(data["compactions"]) if data else 0  # type: ignore[call-overload]


# ---------------------------------------------------------------------------
# Câu trả lời offline dùng chung (Baseline đưa fact trong thread, Advanced đưa fact từ User.md)
# ---------------------------------------------------------------------------

_ANSWER_LABELS = {
    "name": "Tên",
    "location": "Nơi ở hiện tại",
    "profession": "Nghề nghiệp hiện tại",
    "response_style": "Style trả lời",
    "favorite_drink": "Đồ uống yêu thích",
    "favorite_food": "Món ăn yêu thích",
    "pet": "Thú cưng",
    "interests": "Mối quan tâm",
}
_ANSWER_ORDER = ("name", "location", "profession", "response_style", "favorite_drink", "favorite_food", "pet", "interests")
_ASK_PATTERNS = {
    "name": r"\btên\b|\blà ai\b|tóm tắt|mô tả",
    "location": r"\bở\b|nơi ở|sống|thành phố",
    "profession": r"nghề|làm gì|công việc|\blàm\b.*\bgì\b|tóm tắt|\blà ai\b",
    "response_style": r"style|trả lời|giải thích|trình bày|kiểu",
    "favorite_drink": r"đồ uống|\buống\b",
    "favorite_food": r"\bmón\b|ăn gì",
    "pet": r"nuôi|thú cưng|con vật|con gì",
    "interests": r"quan tâm|sở thích|thích gì|chủ đề|tóm tắt|\blà ai\b",
}


def build_offline_answer(facts: dict[str, str], message: str) -> str:
    """Trả lời xác định từ fact hiện tại. Chỉ nêu giá trị đang hiệu lực, không nhắc lại câu hỏi."""

    sentences = split_sentences(message)
    if not any(_is_question(s) for s in sentences):
        return "Đã ghi nhận."
    text = normalize_text(message).lower()
    wanted = [f for f in _ANSWER_ORDER if re.search(_ASK_PATTERNS[f], text)]
    if not wanted:
        wanted = [f for f in _ANSWER_ORDER if f in facts]
    if not wanted:
        return "Mình chưa có thông tin nào về bạn."
    lines = []
    for fld in wanted:
        value = facts.get(fld)
        label = _ANSWER_LABELS[fld]
        if not value:
            lines.append(f"{label}: chưa có thông tin")
            continue
        if fld == "interests":
            value = ", ".join(value.split(", ")[:4])
        if fld == "pet":
            value = f"nuôi {value}"
        lines.append(f"{label}: {value}")
    if "bullet" in facts.get("response_style", ""):
        return "\n".join(f"- {line}" for line in lines)
    return ". ".join(lines) + "."
