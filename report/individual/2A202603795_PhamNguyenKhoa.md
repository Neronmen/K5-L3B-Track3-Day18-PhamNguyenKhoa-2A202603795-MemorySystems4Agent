# Báo cáo cá nhân — Day18 Track3: Memory Systems for AI Agent

## Thông tin và cách tái hiện

- Họ và tên: Phạm Nguyên Khoa
- MSSV: 2A202603795
- Link repo: https://github.com/Neronmen/K5-L3B-Track3-Day18-PhamNguyenKhoa-2A202603795-MemorySystems4Agent
- Commit code đã chạy log: `702aaab` (code + log core/student/benchmark; log được chạy lại ở code này, kết quả offline không đổi so với `c5c0d52`)
- Môi trường: Windows 11, Python 3.13.15, venv `.venv`, `pytest 8.4.2`, `tabulate 0.9.0`, `python-dotenv 1.0.1`. Phần core/test/benchmark chính không dùng API key hay mạng; chỉ riêng bonus B3 có gọi Gemini (xem bên dưới).

```bash
python -m venv .venv && source .venv/Scripts/activate
python -m pip install -r lab/config/requirements.txt
python lab/tools/check_frozen.py                              # FROZEN OK: 39/39
python lab/tools/test_lab.py lab/tests/autograder -q          # 27 passed
python lab/tools/test_lab.py lab/tests/student -q             # 10 passed
python lab/tools/test_lab.py -q                               # 57 passed
python lab/src/benchmark.py                                   # chạy 2 lần, output giống hệt
```

Log thật nằm ở `lab/results/`: `check-frozen.txt`, `pytest-core.txt`, `pytest-student.txt`, `pytest-all.txt`, `benchmark.txt`, `benchmark-run2.txt` (lần chạy thứ hai; `diff` hai file benchmark không có khác biệt). Mọi lệnh đều thoát với mã 0 (dùng `set -o pipefail`).

## Thiết kế CP1–CP3

**Ba lớp memory.** (1) *Short-term*: danh sách message theo thread (`SessionState.messages` ở Baseline; `CompactMemoryManager.state[thread]["messages"]` ở Advanced). (2) *Persistent*: `User.md` riêng từng user qua `UserProfileStore`, sống sót khi tạo instance mới. (3) *Compact*: khi một thread vượt ngưỡng token, phần message cũ được chuyển vào `summary`, giữ nguyên `keep_messages` message gần nhất.

**Estimator** (`estimate_tokens`, `memory_store.py`): `ceil(len(text.strip())/4)`, chuỗi rỗng hoặc chỉ khoảng trắng → 0, còn lại ≥ 1. Cả hai agent và benchmark dùng chung hàm này nên không đổi cách đếm giữa các agent.

**Hồ sơ `User.md`** (`UserProfileStore`, `parse_profile`, `render_profile`): markdown có cấu trúc `- field: giá trị`. Field đơn trị (`name`, `location`, `profession`, `favorite_drink`, `favorite_food`, `pet`): giá trị mới *thay* giá trị cũ, đó là cơ chế correction. Field đa trị (`interests`, `response_style`): hợp nhất không trùng, giới hạn 12/8 mục, loại mục ít được nhắc nhất khi vượt giới hạn. Mỗi mục có metadata `{s=số lần nhắc,t=lượt cuối}` chỉ được ghi khi cần (phục vụ B2). Dòng lạ trong file (không theo định dạng) được giữ nguyên, không bị ghi đè. `upsert_facts` chỉ ghi file khi có thay đổi.

**CRUD và bảo vệ đường dẫn**: `path_for` chỉ chấp nhận ID khớp `^[\w.-]{1,64}$`, cấm `..`, cấm bắt đầu bằng `.`, cấm tên thiết bị Windows (`con`, `nul`...), rồi kiểm tra lại `resolve().is_relative_to(root)`. Do Windows không phân biệt hoa/thường, ID có chữ hoa được thêm hậu tố hash SHA-1 để `A` và `a` không dùng chung file. `write_text` ghi bytes UTF-8 (không đổi `\n` thành `\r\n`); `edit_text` thay đúng lần xuất hiện đầu và trả `False` khi không thấy chuỗi.

**Trích fact** (`extract_profile_candidates` / `extract_profile_updates`): tách câu bằng `split_sentences` → bỏ câu hỏi (dấu `?`, `là gì`, `ở đâu`, `nhắc lại`...) và câu giả định mở đầu `Nếu` → tách mệnh đề theo `, ; :` và `chứ/nhưng/dù/vì/nên/để` → bỏ mệnh đề chứa marker phủ định/nhiễu (`không còn`, `lúc đầu`, `chỉ là`, `đùa`, `họp`, `công tác`, `đừng`...). Nơi ở chỉ nhận khi địa danh đứng ngay sau `ở/tại/sang/về/đến/tới` (hoặc `nơi ở ... là`), nên "Hà Nội chỉ là nơi đi họp" và "chuyển sang product manager chỉ là câu đùa" không bao giờ thành fact. Mệnh đề hợp lệ sau cùng thắng: "không còn ở Đà Nẵng, giờ chuyển sang sống ở Huế" → Huế. Các quy tắc là tổng quát (cụm `làm/chuyển sang ... <x> engineer`, `tên là <Chữ Hoa>`, `nuôi ... <loài> tên <Tên>`), không khớp câu chữ của dataset.

**Summary / compact** (`merge_summary`, `CompactMemoryManager`): `append` thêm message; nếu `len(messages) > keep` *và* `tokens(summary) + Σ tokens(messages) > threshold` thì chuyển `messages[:-keep]` vào summary và tăng `compactions` đúng một. Summary gồm dòng `Facts: k=v ; ...` (kế thừa từ summary trước, fact mới ghi đè) và tối đa 6 ghi chú ngắn 80 ký tự, nên bị chặn kích thước nhưng không mất fact (test `test_repeated_compaction_preserves_earlier_stable_fact` kiểm "Ngọc An" sau ≥ 2 lần nén). Ngưỡng là điều kiện kích hoạt, không phải trần: message quá dài hoặc phần recent đã vượt ngưỡng vẫn được giữ.

**Tách user/thread**: Advanced dùng khoá compact `user::thread` (`AdvancedAgent._key`) nên hai user trùng tên thread không lẫn lịch sử; `compaction_count(thread_id)` cộng các khoá của thread đó. Baseline không bao giờ chạm vào đĩa; fact chỉ lấy từ chính thread hiện tại.

**Luồng một lượt Advanced** (`_reply_offline`): trích fact → lọc theo `confidence_threshold` → ghi `User.md` → append user → đo prompt = `tokens(User.md) + tokens(summary) + Σ tokens(recent)` (message hiện tại nằm trong recent nên chỉ đếm một lần) → trả lời bằng cách *đọc lại fact từ file* (`profile_store.read_facts`, không dùng dict RAM) → append assistant → cộng counter. Câu trả lời (`build_offline_answer`) chỉ nêu giá trị đang hiệu lực, không liệt kê cả giá trị cũ lẫn mới.

## Hai bảng benchmark CP4

Dán từ `lab/results/benchmark.txt` (log chạy thật, commit `702aaab`; lần chạy 2 giống hệt):

**Standard — 10 conversation / 101 lượt / 14 câu recall**

| Agent    |   Agent tokens only |   Prompt tokens processed |   Cross-session recall |   Response quality |   Memory growth (bytes) |   Compactions |
|----------|---------------------|---------------------------|------------------------|--------------------|-------------------------|---------------|
| Baseline |                2308 |                     10002 |                      0 |                  1 |                       0 |             0 |
| Advanced |                2453 |                     21541 |                      1 |                  5 |                     510 |             0 |

**Long-Context Stress — 1 conversation / 16 lượt / 3 câu recall**

| Agent    |   Agent tokens only |   Prompt tokens processed |   Cross-session recall |   Response quality |   Memory growth (bytes) |   Compactions |
|----------|---------------------|---------------------------|------------------------|--------------------|-------------------------|---------------|
| Baseline |                2623 |                     21375 |                      0 |                  1 |                       0 |             0 |
| Advanced |                2643 |                      8649 |                      1 |                  5 |                     325 |            10 |

**Công thức và phạm vi đo**
- *Recall* (`recall_points`): chuẩn hoá Unicode NFC + `casefold()`; đủ mọi chuỗi kỳ vọng = 1, một phần = 0.5, không có = 0, expected rỗng = 0; lấy trung bình theo câu recall.
- *Quality 0–5* (`heuristic_quality`) = `3 × tỉ lệ chuỗi kỳ vọng có mặt` + `1 × [0 < tokens(answer) ≤ 120]` (ngắn gọn) + `1 × [answer không rỗng và không chứa "chưa có thông tin"/"không biết"]`. Đây chỉ là heuristic so khớp chuỗi, không phải đánh giá ngữ nghĩa của LLM thật.
- *Agent tokens only*: Σ (`estimate(user)` + `estimate(assistant)`) của mọi lượt, gồm cả lượt recall. *Prompt tokens processed*: Σ context thực dùng mỗi lượt (profile + summary + recent/lịch sử + message hiện tại một lần). *Compactions*: tổng ở mọi thread training và recall. *Memory growth*: Σ (`size` sau − trước) `User.md` của mọi user trong suite.
- Giao thức (`run_agent_benchmark`): mỗi conversation nạp vào thread `"<id>::train"`, rồi *mỗi câu recall một thread mới* `"<id>::recall::<i>"`; hồ sơ của cùng user được giữ qua các conversation trong suite; `expected_contains` chỉ đi vào hàm chấm. Mỗi suite × agent dùng `TemporaryDirectory` + `dataclasses.replace(config, state_dir=...)` nên lần chạy sau luôn bắt đầu sạch; output không chứa đường dẫn tạm nên hai lần chạy giống hệt (đã `diff`).

## Phân tích và test CP5

**Recall qua instance mới.** Advanced đạt recall 1.0 ở cả hai suite vì mọi câu recall chạy ở thread mới và câu trả lời đọc từ `User.md` trên đĩa; Baseline đạt 0 vì fact chỉ sống trong thread training. Test `test_cross_session_recall` tạo lại `AdvancedAgent` từ cùng `state_dir` để chứng minh đây là persistence thật, không phải dict RAM.

**Vì sao Advanced tốn hơn ở hội thoại ngắn.** Ở Standard, Advanced xử lý 21 541 prompt token so với 10 002 của Baseline (gấp ~2,15 lần), và 2 453 so với 2 308 agent token. Lý do: mỗi lượt Advanced phải mang theo cả `User.md` (lớn dần đến vài trăm byte) cộng recent, trong khi thread mỗi conversation chỉ ~10 lượt nên lịch sử đầy đủ của Baseline vẫn ngắn; ngưỡng 600 token chưa bao giờ bị vượt nên 0 compaction. Đây là chi phí cố định của persistent memory. Baseline rẻ hơn nhưng recall = 0.

**Token hội thoại và token prompt.** Agent tokens chỉ cộng user + assistant một lần; prompt tokens cộng *toàn bộ ngữ cảnh được xử lý lại ở mỗi lượt*, nên với Baseline tăng bậc hai theo độ dài thread (Stress: 2 623 token hội thoại nhưng 21 375 prompt, gấp ~8,1 lần).

**Compact ở thread dài.** Ở Stress, 16 lượt rất dài làm Baseline xử lý 21 375 prompt token, còn Advanced chỉ 8 649 (giảm ~59,5%) với 10 lần compact; recall vẫn 1.0 vì fact ổn định nằm ở `User.md` và dòng `Facts:` của summary. Test `test_compact_reduces_prompt_load_on_long_thread` (student) kiểm tỉ lệ prompt Advanced/Baseline < 0.5 trên thread 30 lượt, và autograder kiểm `0 < advanced < baseline`.

**Memory growth, fact sai và giới hạn.** `User.md` tăng 510 byte (Standard) và 325 byte (Stress); nó chỉ phình theo số fact, không theo số lượt, nhờ cap 12/8 mục và hợp nhất trùng. Rủi ro còn lại: (1) trích fact bằng luật có thể ghi nhầm hoặc bỏ sót với cách diễn đạt lạ (ví dụ sở thích "tin này" bị lọc nhờ danh sách từ cấm, nhưng danh sách đó là heuristic); (2) summary chỉ giữ 6 ghi chú × 80 ký tự nên *mất* chi tiết không phải fact ổn định (số liệu tin tức trong Stress); (3) mối quan tâm có thể bị coi là đúng mãi dù đã lỗi thời (xem B2); (4) recall bằng so khớp chuỗi không phân biệt câu trả lời có chuỗi đúng nhưng ý sai, nên test correction kiểm cả giá trị *không được xuất hiện*; (5) Baseline/Advanced đều là mô phỏng offline xác định — token là ước lượng `len/4`, không phải hoá đơn API và không đo chất lượng LLM thật.

**Bốn test cá nhân** (`lab/tests/student/test_agents.py`, đều có assertion về kết quả):
1. `test_user_markdown_read_write_edit`: nội dung sau edit, edit chuỗi không có → `False` và file không đổi, user khác không bị ảnh hưởng, đọc lại bằng store mới, kích thước byte, ID `../`, `..\`, `C:/` không thoát khỏi thư mục.
2. `test_compact_trigger`: `compactions ≥ 2`, `messages` đúng bằng 2 message cuối theo thứ tự, "ngọc an" còn trong summary sau nhiều lần nén, thread khác không có compaction.
3. `test_cross_session_recall`: Advanced instance mới + thread mới nhớ tên và nơi ở; Baseline nhớ ở thread cũ, quên ở thread mới, không tạo `User.md` (chỉ có đúng một file `User.md` trong state).
4. `test_compact_reduces_prompt_load_on_long_thread`: Advanced có compaction, Baseline có 0, tỉ lệ prompt < 0.5.

Ca ngoài dataset (`lab/tests/student/test_extra_cases.py`, 6 test): tên/thành phố/nghề khác (Minh Thư, Cần Thơ, data scientist); correction cách nói khác ("dọn nhà", "chuyển sang data analyst") và kiểm response *không* chứa giá trị cũ; câu hỏi chứa địa danh (Singapore), chuyến công tác (Tokyo) và nơi đi họp (Seoul) không ghi vào `User.md`; B1; B2 hai ca. Log: `lab/results/pytest-core.txt` (27 passed), `pytest-student.txt` (10 passed), `pytest-all.txt` (57 passed).

**Một lỗi đã tìm được và sửa.** Khi xem hồ sơ Advanced sau khi chạy dataset Standard, mục `interests` chứa rác `là mì Quảng` (và `kỹ thuật`): cụm "Món ăn *yêu thích* là mì Quảng" khớp nhầm từ khoá `thích` của luật sở thích. Tôi sửa bằng lookbehind `(?<!yêu )\bthích` và thêm `kỹ thuật` vào danh sách từ cấm của mục sở thích. Bằng chứng kiểm lại: chạy lại benchmark, hồ sơ không còn mục rác (Memory growth Standard giảm 543 → 510 byte), recall vẫn 1.0 và cả 57 test vẫn pass.

## Bonus và tự đánh giá

**B1 — Confidence threshold (có làm).** `extract_profile_candidates` gán confidence 0.9 cho câu khẳng định trực tiếp và 0.4 cho câu rào đón ("hình như", "có lẽ", "chắc là", "đang cân nhắc"...). `AdvancedAgent` chỉ ghi fact có confidence ≥ `config.confidence_threshold` (mặc định 0.7). Đối chứng thật trong `benchmark.txt` (user đã ở Huế, sau đó nói "Hình như mình đang sống ở Hà Nội thì phải."): ngưỡng 0.3 → trả lời "Nơi ở hiện tại: Hà Nội." (fact không chắc ghi đè fact thật, User.md 54 byte); ngưỡng 0.7 → "Nơi ở hiện tại: Huế." (50 byte). Test: `test_b1_confidence_threshold_before_after`. Rủi ro: ngưỡng cao có thể bỏ lỡ fact thật được nói dè dặt.

**B2 — Memory decay (có làm).** Mỗi mục lưu số lần nhắc và lượt cuối. Khi bật `AdvancedAgent.decay_max_idle_turns`, mối quan tâm chỉ nhắc đúng 1 lần và im lặng quá N lượt sẽ bị quên; fact cốt lõi (tên, nơi ở, nghề, style...) và mục được nhắc ≥ 2 lần không bao giờ decay. Đối chứng thật trong `benchmark.txt` (nhắc "Rust" một lần, sau đó 6 lượt không liên quan): decay tắt → "Tên: Lan Anh. Mối quan tâm: Rust."; decay bật (idle > 3) → "Tên: Lan Anh. Mối quan tâm: chưa có thông tin.". Test xác định theo số lượt (không phụ thuộc đồng hồ): `test_b2_decay_forgets_stale_interest_but_keeps_core_facts`, `test_b2_decay_keeps_repeated_interest`. Nguy cơ: quên một sở thích vẫn còn đúng chỉ vì lâu không được nhắc, nên decay tắt mặc định và không bật trong benchmark chính.

**B3 — Live mode (có làm).** Provider: Gemini, model `gemini-3.5-flash-lite` (free tier), cấu hình qua `.env` (`LLM_PROVIDER`, `LLM_MODEL`, `GEMINI_API_KEY`; `.env` nằm trong `.gitignore`, không commit). Code: cả hai agent bật live khi `not force_offline and config.live_mode`, dùng `build_chat_model(self.config.model)` có sẵn (`_maybe_build_langchain_agent`). *Baseline live* chỉ gửi lịch sử của chính thread đó; *Advanced live* vẫn dùng lớp memory của lab (extraction → `User.md` → compact) rồi đưa `<profile>`, `<summary>` và recent vào prompt cho model trả lời. Token prompt live lấy từ `usage_metadata` do provider báo về (fallback sang estimator). Có throttle `LIVE_MIN_INTERVAL_SECONDS` (4 giây) và retry khi bị rate limit. Core và test luôn offline: test ép `LAB_FORCE_OFFLINE=1`, nên người chấm không cần API key; `python lab/src/benchmark.py` (không có `--live`) vẫn cho kết quả offline y hệt trước.

Tái hiện: `python -m pip install -r lab/config/requirements-live.txt` (hoặc `langchain langchain-core langchain-google-genai`), tạo `.env` theo `lab/config/env.example`, rồi `python lab/src/benchmark.py --live > lab/results/benchmark-live.txt`. Log đã kiểm tra: không chứa key (`grep` không thấy `AIza`/`api_key=`); log chỉ in provider và model.

Đối chứng offline vs live trên cùng tập hội thoại (`lab/results/benchmark-live.txt`; Standard chỉ lấy 2 conversation đầu để tiết kiệm quota):

| Suite | Agent | Agent tokens | Prompt tokens | Recall | Quality | Memory growth | Compactions |
|---|---|---:|---:|---:|---:|---:|---:|
| Standard (2 conv) | Baseline offline | 412 | 1719 | 0 | 1 | 0 | 0 |
| Standard (2 conv) | Advanced offline | 412 | 2800 | 1 | 5 | 265 | 0 |
| Standard (2 conv) | Baseline live | 822 | 4910 | 0 | 1 | 0 | 0 |
| Standard (2 conv) | Advanced live | 1198 | 9303 | 1 | 5 | 265 | 1 |
| Stress | Baseline offline | 2623 | 21375 | 0 | 1 | 0 | 0 |
| Stress | Advanced offline | 2643 | 8649 | 1 | 5 | 325 | 10 |
| Stress | Baseline live | 4277 | 37621 | 0 | 1 | 0 | 0 |
| Stress | Advanced live | 5593 | 17302 | 1 | 5 | 325 | 28 |

Nhận xét: (1) kết luận không đổi giữa offline và live: Advanced giữ recall 1.0, Baseline 0; ở Stress Advanced vẫn xử lý ít prompt hơn Baseline (17 302 so với 37 621, giảm ~54%). (2) Live tốn hơn rõ rệt: model trả lời dài hơn câu offline nên agent tokens tăng (Stress Advanced 2 643 → 5 593), và prompt tokens là số token thật do provider đếm nên lớn hơn estimator `len/4`; câu dài cũng làm compact xảy ra nhiều hơn (10 → 28). (3) Memory growth giống hệt offline vì lớp ghi `User.md` là code của lab, không phụ thuộc model. (4) Quality/recall vẫn là heuristic so khớp chuỗi trên một lần chạy, không phải đánh giá ngữ nghĩa và không có tính lặp lại như offline (model có tính ngẫu nhiên, free tier có thể đổi hành vi).

Chi phí và rủi ro: free tier không tốn tiền nhưng bị giới hạn RPM/quota nên phải throttle (~38 lượt/agent cho Stress và chạy mất vài phút); với bản trả phí, chi phí tỉ lệ với tổng prompt token ở bảng trên, nên Baseline thread dài tốn gấp ~2,2 lần Advanced ở Stress. Rủi ro: dữ liệu hội thoại được gửi tới nhà cung cấp (chỉ dùng dữ liệu mẫu của lab, không dùng thông tin cá nhân thật); model có thể bịa hoặc lẫn fact cũ/mới dù profile đúng; key phải giữ ngoài repo (`.env`).

**Tự chấm (phỏng theo `docs/RUBRIC.md`, có bằng chứng log):**

| Mã | Tiêu chí | Tự chấm |
|---|---|---:|
| C1 | estimator dùng chung, ổn định | 5/5 |
| C2 | CRUD hồ sơ và đường dẫn user | 10/10 |
| C3 | compact có tác dụng | 15/15 |
| C4 | Baseline và counter | 10/10 |
| C5 | persistent recall | 15/15 |
| C6 | correction, nhiễu, tách user | 10/10 |
| C7 | định nghĩa chỉ số | 10/10 |
| C8 | giao thức benchmark | 10/10 |
| C9 | test cá nhân | 5/5 |
| C10 | báo cáo và bằng chứng | 10/10 |
| | **Bắt buộc** | **100/100** |
| B1 / B2 / B3 | bonus | 3/3 · 3/3 · 4/4 → **10/10** |

Phần còn thiếu / hạn chế: live chỉ chạy trên một model và tập con Standard (2 conversation) do quota free tier, một lần chạy nên không lặp lại được như offline; trích fact bằng luật nên chưa phủ hết cách diễn đạt; người chấm vẫn có thể hạ điểm theo nhận định đọc code và vấn đáp, tự chấm chỉ là ước lượng của tôi.

## AI, tài liệu tham khảo và khó khăn

- **Công cụ AI:** Claude Code (Anthropic) hỗ trợ đọc đề, thiết kế và sinh bản nháp code, test và báo cáo. Tôi chịu trách nhiệm chạy lại toàn bộ lệnh, đối chiếu log, đọc hồ sơ `User.md` do agent sinh ra để kiểm tra fact sai, và có thể giải thích từng hàm. Mọi số liệu trong báo cáo này được sao từ log chạy thật ở `lab/results/`, không có bảng ví dụ nào được dùng thay thế.
- **Nguồn tham khảo:** `README.md`, `docs/contracts.md`, `docs/CHECKPOINTS.md`, `docs/RUBRIC.md`, `docs/student_guide.md`, `docs/exercises.md` và test cố định trong `lab/tests/autograder/` (chỉ đọc, không sửa; `check_frozen.py` báo `FROZEN OK: 39/39`).
- **Khó khăn và quyết định:** (1) tách "nơi ở" khỏi "nơi đi họp"/câu đùa mà không viết rule riêng cho dataset: chọn ràng buộc theo giới từ đứng ngay trước địa danh và loại theo từng mệnh đề; (2) không để từ `yêu thích` kích hoạt luật `thích` (lỗi đã nêu ở trên); (3) để Baseline vẫn trả lời đúng trong thread hiện tại nhưng không chạm đĩa, giữ phép so sánh có nghĩa; (4) live: Gemini free tier cần throttle và model 3.5 flash lite bỏ qua tham số `temperature` (có cảnh báo), nên kết quả live không xác định; (5) ghi log bằng Git Bash `tee` (UTF-8) thay vì `Tee-Object` của PowerShell 5.1 vì ra UTF-16.
