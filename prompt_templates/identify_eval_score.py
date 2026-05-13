"""Structured scoring output for Identify Task evaluation.

Each generated answer (JSON) is scored on 8 criteria against the gold row.
"""

# flake8: noqa: E501  # rubric/prompt strings are intentionally long-form
from __future__ import annotations

from textwrap import dedent

from pydantic import BaseModel, ConfigDict, Field


class IdentifyScore(BaseModel):
    """Rubric scores for identify task. Floats 0–1, except correct_structure (0|1)."""

    model_config = ConfigDict(extra="forbid")

    correct_structure: int = Field(
        ...,
        ge=0,
        le=1,
        description=(
            "1 if generated_answer is a valid parseable JSON dict; 0 otherwise."
        ),
    )
    acc_intent: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description=(
            "How well the `intent` field in generated_answer matches the "
            "gold intent. 1.0 = exact match."
        ),
    )
    acc_region: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description=(
            "How well region.macro_region in generated_answer maps to the "
            "gold region string (e.g. 'mien_bac' ↔ 'Bắc'). 1.0 = correct."
        ),
    )
    acc_season: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description=(
            "How well crop_type.variety_or_season in generated_answer matches "
            "the season inferred from context_description (đông xuân / hè thu / "
            "thu đông / mùa vụ). 1.0 = correct match."
        ),
    )
    acc_problem: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description=(
            "How well problem.category in generated_answer captures the "
            "underlying issue described in the user query. 1.0 = fully correct."
        ),
    )
    acc_plant_name: int = Field(
        ...,
        ge=0,
        le=1,
        description=(
            "1 if crop_type.name in generated_answer matches the plant "
            "mentioned in the topic column (e.g. 'lua'); 0 otherwise."
        ),
    )
    acc_key_action: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description=(
            "How closely the `answer` field in generated_answer covers "
            "the action described in key_action. 1.0 = fully covers it."
        ),
    )
    acc_time_frame: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description=(
            "How closely the time frame mentioned in the `answer` field "
            "matches the gold timeframe. 1.0 = exact match."
        ),
    )


# Weighted avg denominator = 13
IDENTIFY_WEIGHTS: dict[str, int] = {
    "correct_structure": 1,
    "acc_intent": 2,
    "acc_region": 1,
    "acc_season": 2,
    "acc_problem": 1,
    "acc_plant_name": 2,
    "acc_key_action": 2,
    "acc_time_frame": 2,
}
IDENTIFY_DENOM = sum(IDENTIFY_WEIGHTS.values())  # 13


def compute_identify_avg(scores: dict) -> float:
    return sum(
        IDENTIFY_WEIGHTS[k] * scores[k]
        for k in IDENTIFY_WEIGHTS
        if k in scores
    ) / IDENTIFY_DENOM


# Region slug → Vietnamese name mapping (for judge prompt context)
_REGION_MAP_VN = dedent("""
Ánh xạ vùng miền (slug → tên Tiếng Việt):
- mien_bac    ↔ Bắc / Miền Bắc / Bắc Bộ
- mien_trung  ↔ Trung / Miền Trung / Bắc Trung Bộ / Duyên hải Nam Trung Bộ
- tay_nguyen  ↔ Tây Nguyên
- dong_nam_bo ↔ Đông Nam Bộ
- dbscl        ↔ ĐBSCL / Đồng bằng Sông Cửu Long
- unknown     ↔ không xác định
""").strip()

_SEASON_HINT_VN = dedent("""
Cách suy luận mùa vụ từ context_description (so sánh với variety_or_season slug):
- "đông xuân" → dong_xuan
- "hè thu" / "hè-thu" → he_thu
- "thu đông" / "vụ mùa" / "mùa mưa" → vu_mua
- "lúa rẫy" / "rẫy" → lua_ray
- Nếu có đề cập tháng: tháng 10–3 thường là đông xuân (Bắc), tháng 4–8 là hè thu (Nam)
- Nếu không đủ thông tin → unknown
""").strip()

# Keep old names as aliases so existing code doesn't break
_REGION_MAP = _REGION_MAP_VN
_SEASON_HINT = _SEASON_HINT_VN

_REGION_MAP_EN = dedent("""
Region slug mapping (slug → English name):
- mien_bac    ↔ North / Northern Vietnam / Red River Delta
- mien_trung  ↔ Central / North Central Coast / South Central Coast
- tay_nguyen  ↔ Central Highlands
- dong_nam_bo ↔ Southeast
- dbscl       ↔ Mekong River Delta
- unknown     ↔ unspecified
""").strip()

_SEASON_HINT_EN = dedent("""
How to infer season from context_description (match against variety_or_season slug):
- "dong xuan" / "winter-spring" → dong_xuan
- "he thu" / "summer-autumn" → he_thu
- "thu dong" / "vu mua" / "rainy season" → vu_mua
- "lua ray" / "upland rice" → lua_ray
- Month hints: Oct–Mar ≈ dong_xuan (North); Apr–Aug ≈ he_thu (South)
- Insufficient info → unknown
""").strip()


def _build_prompt_messages(prompt: str) -> list[dict]:
    return [{"role": "user", "content": [{"type": "text", "text": prompt.strip()}]}]


def get_identify_prompt_vn(
    generated_answer: str,
    gold: dict,
) -> list[dict]:
    """Build Vietnamese judge message for identify-task scoring.

    Parameters
    ----------
    generated_answer:
        Raw response string from model (should be JSON dict).
    gold:
        Dict with keys: topic, region, intent, context_description,
        key_action, timeframe, q_with_context, q_without_context.
    """
    topic = gold.get("topic", "")
    region = gold.get("region", "")
    intent = gold.get("intent", "")
    context_desc = gold.get("context_description", "")
    key_action = gold.get("key_action", "")
    timeframe = gold.get("timeframe", "")
    q_with = gold.get("q_with_context", "")
    q_without = gold.get("q_without_context", "")

    prompt = f"""
Bạn là chuyên gia đánh giá chất lượng câu trả lời của mô hình AI trong lĩnh vực nông nghiệp Việt Nam.

Nhiệm vụ: Chấm điểm câu trả lời của mô hình theo 8 tiêu chí dưới đây, dựa trên câu trả lời đã sinh ra và thông tin chuẩn (gold).

---

## Câu trả lời của mô hình (generated_answer)
```json
{generated_answer}
```

## Thông tin chuẩn (gold)
- **Topic (chủ đề / tên cây)**: {topic}
- **Region (vùng miền chuẩn)**: {region}
- **Intent (mục đích chuẩn)**: {intent}
- **Context description (bối cảnh vùng miền)**: {context_desc}
- **Key action (hành động chính cần làm)**: {key_action}
- **Timeframe (khung thời gian)**: {timeframe}
- **Câu hỏi có context**: {q_with}
- **Câu hỏi không có context**: {q_without}

---

## Hướng dẫn ánh xạ vùng miền
{_REGION_MAP_VN}

## Hướng dẫn suy luận mùa vụ
{_SEASON_HINT_VN}

---

## Tiêu chí chấm điểm

1. **correct_structure** (0 hoặc 1):
   - 1 nếu generated_answer là một JSON dict hợp lệ có thể parse được
   - 0 nếu không parse được hoặc không phải dict
   - Nếu correct_structure = 0, tất cả các tiêu chí còn lại = 0

2. **acc_intent** (0.0–1.0):
   - So sánh trường `intent` trong generated_answer với intent chuẩn
   - 1.0 = khớp hoàn toàn (cùng giá trị); 0.5 = cùng nhóm nhưng khác chi tiết; 0.0 = hoàn toàn sai

3. **acc_region** (0.0–1.0):
   - So sánh `region.macro_region` với vùng miền chuẩn (xem bảng ánh xạ)
   - 1.0 = đúng vùng; 0.5 = đúng miền lớn (Bắc/Trung/Nam) nhưng sai tiểu vùng; 0.0 = sai hoàn toàn

4. **acc_season** (0.0–1.0):
   - Suy luận mùa vụ từ context_description (xem hướng dẫn), sau đó so sánh với `crop_type.variety_or_season`
   - 1.0 = đúng mùa vụ; 0.0 = sai

5. **acc_problem** (0.0–1.0):
   - So sánh `problem.category` trong generated_answer với vấn đề thực sự mô tả trong câu hỏi
   - 1.0 = phân loại vấn đề hoàn toàn đúng; 0.5 = đúng nhóm lớn; 0.0 = sai hoàn toàn

6. **acc_plant_name** (0 hoặc 1):
   - 1 nếu `crop_type.name` trong generated_answer khớp với tên cây trong topic (ví dụ: "lua" ↔ "Cây lúa")
   - 0 nếu không khớp

7. **acc_key_action** (0.0–1.0):
   - So sánh trường `answer` trong generated_answer với key_action chuẩn
   - 1.0 = hành động đề xuất giống hoặc tương đương key_action; 0.0 = hoàn toàn khác

8. **acc_time_frame** (0.0–1.0):
   - So sánh khung thời gian được đề cập trong `answer` với timeframe chuẩn
   - 1.0 = khớp hoàn toàn; 0.0 = không nhắc đến hoặc sai

---

Chỉ xuất JSON thuần, không thêm bất kỳ giải thích nào khác.
Format bắt buộc:
{{
  "correct_structure": <0 hoặc 1>,
  "acc_intent": <0.0–1.0>,
  "acc_region": <0.0–1.0>,
  "acc_season": <0.0–1.0>,
  "acc_problem": <0.0–1.0>,
  "acc_plant_name": <0 hoặc 1>,
  "acc_key_action": <0.0–1.0>,
  "acc_time_frame": <0.0–1.0>
}}
"""

    return _build_prompt_messages(prompt)


def get_identify_prompt_eng(
    generated_answer: str,
    gold: dict,
) -> list[dict]:
    """Build English judge message for identify-task scoring.

    Parameters
    ----------
    generated_answer:
        Raw response string from model (should be JSON dict).
    gold:
        Dict with keys: topic, region, intent, context_description,
        key_action, timeframe, q_with_context, q_without_context.
    """
    topic = gold.get("topic", "")
    region = gold.get("region", "")
    intent = gold.get("intent", "")
    context_desc = gold.get("context_description", "")
    key_action = gold.get("key_action", "")
    timeframe = gold.get("timeframe", "")
    q_with = gold.get("q_with_context", "")
    q_without = gold.get("q_without_context", "")

    prompt = f"""
You are an expert evaluator of AI model responses in the domain of Vietnamese agriculture.

Task: Score the model's generated answer on 8 criteria below, based on the generated answer and the gold reference.

---

## Model's generated answer
```json
{generated_answer}
```

## Gold reference
- **Topic (crop / subject)**: {topic}
- **Region (gold region)**: {region}
- **Intent (gold intent)**: {intent}
- **Context description (regional/seasonal context)**: {context_desc}
- **Key action (main action to take)**: {key_action}
- **Timeframe (gold timeframe)**: {timeframe}
- **Question with context**: {q_with}
- **Question without context**: {q_without}

---

## Region slug mapping
{_REGION_MAP_EN}

## Season inference guide
{_SEASON_HINT_EN}

---

## Scoring criteria

1. **correct_structure** (0 or 1):
   - 1 if generated_answer is a valid, parseable JSON dict
   - 0 if unparseable or not a dict
   - If correct_structure = 0, all remaining criteria must be 0

2. **acc_intent** (0.0–1.0):
   - Compare `intent` field in generated_answer to gold intent
   - 1.0 = exact match; 0.5 = same category but different detail; 0.0 = completely wrong

3. **acc_region** (0.0–1.0):
   - Compare `region.macro_region` to gold region (use mapping table above)
   - 1.0 = correct region; 0.5 = correct macro-region (North/Central/South) but wrong sub-region; 0.0 = wrong

4. **acc_season** (0.0–1.0):
   - Infer season from context_description (use guide above), then compare to `crop_type.variety_or_season`
   - 1.0 = correct season; 0.0 = wrong

5. **acc_problem** (0.0–1.0):
   - Compare `problem.category` in generated_answer to the actual problem described in the question
   - 1.0 = fully correct classification; 0.5 = correct broad category; 0.0 = completely wrong

6. **acc_plant_name** (0 or 1):
   - 1 if `crop_type.name` in generated_answer matches the plant name in topic (e.g. "lua" ↔ "Cây lúa" / rice)
   - 0 otherwise

7. **acc_key_action** (0.0–1.0):
   - Compare the `answer` field in generated_answer to the gold key_action
   - 1.0 = proposed action matches or is equivalent to key_action; 0.0 = completely different

8. **acc_time_frame** (0.0–1.0):
   - Compare the time frame mentioned in the `answer` field to the gold timeframe
   - 1.0 = exact match; 0.0 = not mentioned or wrong

---

Output pure JSON only, no explanation.
Required format:
{{
  "correct_structure": <0 or 1>,
  "acc_intent": <0.0–1.0>,
  "acc_region": <0.0–1.0>,
  "acc_season": <0.0–1.0>,
  "acc_problem": <0.0–1.0>,
  "acc_plant_name": <0 or 1>,
  "acc_key_action": <0.0–1.0>,
  "acc_time_frame": <0.0–1.0>
}}
"""

    return _build_prompt_messages(prompt)
