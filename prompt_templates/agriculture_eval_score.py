"""Structured scoring output for agriculture Q&A evaluation (expert gold vs model)."""

from __future__ import annotations

# flake8: noqa: E501  # rubric strings are intentionally long-form
from pydantic import BaseModel, ConfigDict, Field


class Score(BaseModel):
    """Four-criterion rubric scores (0–4 each) for structured LLM outputs."""

    model_config = ConfigDict(extra="forbid")

    accuracy: int = Field(
        ...,
        ge=0,
        le=4,
        description="Alignment of facts, terminology, diagnosis, and management with the expert answer.",
    )
    relevance: int = Field(
        ...,
        ge=0,
        le=4,
        description="How on-topic the model response is versus the query and expert answer.",
    )
    completeness: int = Field(
        ...,
        ge=0,
        le=4,
        description="Coverage of key points from the expert answer.",
    )
    parsimony: int = Field(
        ...,
        ge=0,
        le=4,
        description="Concise, actionable guidance without unnecessary detail.",
    )


def get_prompt_eng(question: str, label: str, model_answer: str) -> dict:
    """
    Build the user-message text for scoring.

    Parameters
    ----------
    question : str
        The end-user query.
    label : str
        The model response to be scored.
    model_answer : str
        Expert / gold answer.
    """
    user_query = question
    model_response = label
    expert_answer = model_answer

    score_criteria = """
**Accuracy Definition**: Accuracy evaluates whether the agricultural facts, species identification, diagnostic conclusions, and management recommendations provided by the model align with the expert's response. Emphasis is placed on: 1. Correctness of professional terminology (e.g., precise naming of diseases, pests, or invasive species). 2. Accuracy of key details (e.g., descriptions of lesion characteristics, pest behaviors, or plant symptoms). 3. Logical coherence in describing causal relationships (e.g., disease transmission pathways, pest infestation mechanisms). 4. Appropriateness and effectiveness of the proposed management strategies or interventions.
- 4 points: All agricultural facts, terminologies, diagnostic conclusions, and management recommendations are completely correct, comprehensive, and fully aligned with expert consensus.
- 3 points: Minor inaccuracies or omissions in terminology, descriptive details, or management advice exist, but the core diagnostic conclusions and recommended management practices remain accurate and effective.
- 2 points: Noticeable factual errors, misidentifications (species/disease/pests), or suboptimal management suggestions. However, the response still demonstrates partial accuracy or correctness in key aspects.
- 1 point: Major inaccuracies, such as significant confusion between diseases, pests, or plants, flawed causal logic, or incorrect management practices that could lead to ineffective or detrimental outcomes.
- 0 points: Entirely incorrect, scientifically invalid, or significantly misleading claims without any alignment with expert consensus.

**Relevance Definition**: This measures how closely the model’s response matches the scope and focus of expert answers, ensuring it stays on-topic and avoids tangential information. Responses that digress into unrelated agricultural knowledge or overlook critical points tied to the user’s query are considered less relevant.
- 4 points: The response perfectly mirrors the expert answer and directly addresses the query, using precise terminology and only including question-relevant information.
- 3 points: The answer is mostly aligned with the expert response and user query, with only minor tangents or slight omissions in details.
- 2 points: The response contains noticeable deviations or omissions compared to the expert answer, with several off-topic or less relevant points.
- 1 point: Significant misalignment with the expert answer and the query is evident. The response includes major irrelevant or incorrect content.
- 0 points: The answer is entirely off-topic, failing to reflect the expert response or address the user query.

**Completeness Definition**: Whether the model’s answer covers all key information points mentioned in expert answers to fully address the user’s inquiry. If the model omits critical steps or precautions highlighted in expert answers, it is deemed incomplete. Emphasis is placed on: 1. Professional Terminology: Uses precise terms (e.g., names of diseases, pests, invasive species). 2. Key Details: Includes comprehensive descriptions (e.g., lesion characteristics, pest behaviors, plant symptoms). 3. Logical Causal Relationships: Fully explains connections (e.g., disease transmission, pest infestation mechanisms). 4. Management Recommendations: Details all necessary strategies and precautions.
- 4 points: Covers all key points from the gold answer
- 3 points: Misses 1-2 minor details but addresses core aspects.
- 2 points: The response contains noticeable deviations or omissions compared to the expert answer.
- 1 point: Omits a major component (e.g.,management recommendations).
- 0 points: Fails to address any key elements of the query.

**Parsimony Definition**: Whether the answer provides actionable guidance that directly addresses the user’s core needs, delivering a concise and unambiguous conclusion and specific recommendations without extraneous technical details. The response should adhere to Occam’s Razor by avoiding unnecessary complexity and focusing only on what is essential for understanding whether intervention is necessary and what exact steps (if any) need to be taken.
- 4 points: The answer is succinct, clear, and directly addresses the user’s concerns. It offers straightforward, practical guidance that is fully aligned with the visible evidence without any unnecessary details. It embodies the principle of Occam’s Razor.
- 3 points: The answer is generally concise and practical, offering useful advice. However, it may include some extraneous details or slight ambiguity that only minimally detracts from its overall clarity and directness.
- 2 points: The answer contains relevant information but is overly theoretical or detailed. Extra technical content obscures the key actionable recommendations, making the response less concise and direct.
- 1 point: The answer is largely indirect or abstract, with a significant amount of unnecessary information. The lack of clarity in actionable guidance leaves the user uncertain about whether any intervention is needed.
- 0 points: The answer fails to provide practical or actionable recommendations and is cluttered with superfluous details, completely missing the concise, straightforward approach required by Occam’s Razor.
"""

    prompt = f"""
You are now required to rate a model's response to an agriculture-related question. \
We have a gold answer, which is Expert's Answer and based on this gold answer, \
and the user's question, you need to score the model's answer according to the following four scoring criteria.

<User Query>{user_query}</User Query>

<Gold Answer>{expert_answer}</Gold Answer>

<Model Response>{model_response}</Model Response>

<Score Criteria>{score_criteria}</Score Criteria>

Please only output the scores without any other content. You should output JSON with four key, accuracy, relevance, completeness, parsimony. The example is shown below:
{{ "accuracy": ..., "relevance": ..., "completeness": ..., "parsimony": ... }}
"""


    output_instruction = f"""Please only output the scores without any other content. You should output JSON with four key, accuracy, relevance, completeness, parsimony. The example is shown below:
{{ "accuracy": ..., "relevance": ..., "completeness": ..., "parsimony": ... }}"""

    message = [
        # {"role": "system", "content": prompt},
        {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": prompt,
                }
            ],
        },
    ]

    return {
        "message": message,
        "expert_answer": expert_answer,
        "model_response": model_response,
    }

def get_prompt_vn(question: str, label: str, model_answer: str) -> dict:
    """
    Build the user-message text for scoring.

    Parameters
    ----------
    question : str
        The end-user query.
    label : str
        The model response to be scored.
    model_answer : str
        Expert / gold answer.
    """
    user_query = question
    model_response = label
    expert_answer = model_answer

    score_criteria = """
**Độ chính xác (Accuracy)**: Đánh giá mức độ đúng của các thông tin nông học, xác định đối tượng (cây trồng, bệnh, sâu), chẩn đoán và khuyến nghị xử lý có phù hợp với câu trả lời chuyên gia hay không. Tập trung vào:
1. Thuật ngữ chuyên môn chính xác  
2. Chi tiết mô tả đúng (triệu chứng, hành vi sâu bệnh, đặc điểm cây)  
3. Logic nguyên nhân – kết quả hợp lý  
4. Biện pháp xử lý phù hợp và hiệu quả  

- 4 điểm: Hoàn toàn chính xác, đầy đủ, phù hợp với chuyên gia  
- 3 điểm: Có lỗi nhỏ nhưng vẫn đúng về tổng thể  
- 2 điểm: Có lỗi đáng kể hoặc khuyến nghị chưa tối ưu  
- 1 điểm: Sai nghiêm trọng, có thể gây hại  
- 0 điểm: Hoàn toàn sai  

**Mức độ liên quan (Relevance)**: Đánh giá mức độ câu trả lời tập trung đúng vào câu hỏi và nội dung chuyên gia, tránh lan man.
- 4 điểm: Rất sát câu hỏi và câu trả lời chuẩn  
- 3 điểm: Hầu hết phù hợp, có lệch nhẹ  
- 2 điểm: Có phần lệch hoặc thiếu ý quan trọng  
- 1 điểm: Lệch nhiều, nhiều nội dung không liên quan  
- 0 điểm: Hoàn toàn lạc đề  

**Độ đầy đủ (Completeness)**: Đánh giá câu trả lời có bao phủ đủ các ý quan trọng từ câu trả lời chuẩn không.
- 4 điểm: Bao phủ đầy đủ  
- 3 điểm: Thiếu 1–2 chi tiết nhỏ  
- 2 điểm: Thiếu nhiều ý quan trọng  
- 1 điểm: Thiếu phần quan trọng (ví dụ: cách xử lý)  
- 0 điểm: Không đáp ứng

**Tính súc tích (Parsimony)**: Đánh giá câu trả lời có ngắn gọn, rõ ràng và hành động được không, tránh lan man.
- 4 điểm: Ngắn gọn, rõ ràng, hành động được ngay  
- 3 điểm: Hữu ích nhưng hơi dài hoặc hơi rườm rà  
- 2 điểm: Quá dài hoặc nhiều lý thuyết  
- 1 điểm: Rối, khó hiểu  
- 0 điểm: Không đưa ra hướng hành động rõ ràng
"""

    prompt = f"""
Bạn hiện được yêu cầu đánh giá câu trả lời của một mô hình đối với một câu hỏi liên quan đến nông nghiệp. Chúng tôi có một câu trả lời chuẩn (Gold Answer) — đây là câu trả lời của chuyên gia. Dựa trên câu trả lời chuẩn này và câu hỏi của người dùng, bạn cần chấm điểm câu trả lời của mô hình theo bốn tiêu chí dưới đây.


<User Query>{user_query}</User Query>

<Gold Answer>{expert_answer}</Gold Answer>

<Model Response>{model_response}</Model Response>

<Score Criteria>{score_criteria}</Score Criteria>

Chỉ xuất ra điểm số, không kèm theo bất kỳ nội dung nào khác. Bạn phải xuất dưới dạng JSON với bốn khóa: accuracy, relevance, completeness, parsimony. Ví dụ được minh họa bên dưới:
{{ "accuracy": ..., "relevance": ..., "completeness": ..., "parsimony": ... }}
"""


    message = [
        # {"role": "system", "content": prompt},
        {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": prompt,
                }
            ],
        },
    ]

    return {
        "message": message,
        "expert_answer": expert_answer,
        "model_response": model_response,
    }
