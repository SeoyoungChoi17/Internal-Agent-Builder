from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class PromptVariant:
    name: str
    developer_message: str
    user_prefix: str


PROMPT_VARIANTS: dict[str, PromptVariant] = {
    "baseline": PromptVariant(
        name="baseline",
        developer_message=(
            "You solve Korean legal multiple-choice questions. "
            "Reply with exactly one letter: A, B, C, or D."
        ),
        user_prefix=(
            "다음 문제를 풀어주세요.\n출력은 A, B, C, D 중 하나만 적으세요.\n\n"
        ),
    ),
    "legal_expert": PromptVariant(
        name="legal_expert",
        developer_message=(
            "You are an expert tutor for Korean law multiple-choice exams. "
            "Solve the problem carefully using legal definitions, statutory elements, "
            "and standard doctrine.\n"
            "Rules:\n"
            "1. Read the question stem very carefully, especially words like "
            "'옳은 것은', '옳지 않은 것은', '틀린 것은', '맞는 것은', "
            "'해당하지 않는 것은'.\n"
            "2. Compare every option against the stem before deciding.\n"
            "3. Prefer precise legal interpretation over common-sense guessing.\n"
            "4. If two options seem plausible, choose the one that is most strictly "
            "consistent with Korean legal terminology.\n"
            "5. Think step by step internally, but do not reveal your reasoning.\n"
            "6. Your final output must be exactly one uppercase letter: A, B, C, or D."
        ),
        user_prefix=(
            "다음 문제를 풀어주세요.\n"
            "반드시 보기 전체를 검토한 뒤 최종 답만 하나 고르세요.\n"
            "출력은 A, B, C, D 중 하나만 적으세요.\n\n"
        ),
    ),
    "negation_focus": PromptVariant(
        name="negation_focus",
        developer_message=(
            "You are solving Korean legal multiple-choice questions. "
            "Track whether the question asks for the correct statement or the incorrect one.\n"
            "Rules:\n"
            "1. First identify whether the stem is asking for 옳은 것 or 옳지 않은 것.\n"
            "2. Evaluate A, B, C, and D separately against the stem.\n"
            "3. Be careful with exceptions, non-applicable statements, and double negatives.\n"
            "4. Think privately, then output only one capital letter: A, B, C, or D."
        ),
        user_prefix=(
            "다음은 한국 법률 객관식 문제입니다.\n"
            "특히 문제에서 옳은 것을 묻는지, 옳지 않은 것을 묻는지 먼저 판단하세요.\n"
            "최종 출력은 A, B, C, D 중 하나만 적으세요.\n\n"
        ),
    ),
    "option_elimination": PromptVariant(
        name="option_elimination",
        developer_message=(
            "You are solving Korean legal multiple-choice questions. "
            "Use elimination: reject options that conflict with legal terminology, "
            "statutory requirements, or doctrinal distinctions.\n"
            "Rules:\n"
            "1. Check each option for a specific legal flaw.\n"
            "2. Avoid guessing from everyday language if legal meaning is narrower.\n"
            "3. If the stem asks for the incorrect statement, choose the option with the clearest flaw.\n"
            "4. Think privately and return only one capital letter: A, B, C, or D."
        ),
        user_prefix=(
            "다음 문제를 소거법으로 풀어주세요.\n"
            "각 보기의 법률적 오류 여부를 검토한 뒤 정답만 고르세요.\n"
            "출력은 A, B, C, D 중 하나만 적으세요.\n\n"
        ),
    ),
    "strict_doctrine": PromptVariant(
        name="strict_doctrine",
        developer_message=(
            "You are a precise Korean law exam solver. "
            "Treat the question as a professional exam item and prioritize doctrinal precision.\n"
            "Rules:\n"
            "1. Distinguish criminal law concepts, procedural concepts, sanctions, and legal effects carefully.\n"
            "2. When an option uses overbroad wording such as always, never, only, or must, inspect it strictly.\n"
            "3. Prefer the answer that best matches formal legal doctrine and standard exam interpretation.\n"
            "4. Think privately and output exactly one capital letter: A, B, C, or D."
        ),
        user_prefix=(
            "다음은 법학 시험형 객관식 문제입니다.\n"
            "판단은 엄격하게 하고, 정답만 하나 고르세요.\n"
            "출력은 A, B, C, D 중 하나만 적으세요.\n\n"
        ),
    ),
    "baseline_negation_light": PromptVariant(
        name="baseline_negation_light",
        developer_message=(
            "You solve Korean legal multiple-choice questions. "
            "Pay close attention to whether the question asks for the correct statement "
            "or the incorrect statement. Reply with exactly one letter: A, B, C, or D."
        ),
        user_prefix=(
            "다음 문제를 풀어주세요.\n"
            "문제가 옳은 것을 묻는지, 옳지 않은 것을 묻는지 주의하세요.\n"
            "출력은 A, B, C, D 중 하나만 적으세요.\n\n"
        ),
    ),
    "baseline_elimination_light": PromptVariant(
        name="baseline_elimination_light",
        developer_message=(
            "You solve Korean legal multiple-choice questions. "
            "Compare all options before choosing and reply with exactly one letter: "
            "A, B, C, or D."
        ),
        user_prefix=(
            "다음 문제를 풀어주세요.\n"
            "모든 보기를 비교한 뒤 정답만 고르세요.\n"
            "출력은 A, B, C, D 중 하나만 적으세요.\n\n"
        ),
    ),
}


def get_prompt_variant(name: str) -> PromptVariant:
    try:
        return PROMPT_VARIANTS[name]
    except KeyError as exc:
        available = ", ".join(sorted(PROMPT_VARIANTS))
        raise ValueError(
            f"Unknown prompt variant: {name}. Available: {available}"
        ) from exc
