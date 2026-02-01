"""Module evaluation : détection d'hallucinations + scoring de confiance."""

from src.evaluation.citation_grounding import evaluate_grounding
from src.evaluation.confidence_scorer import ScoreWeights, build_report
from src.evaluation.exceptions import (
    ConsistencyError,
    EvaluationError,
    NLIModelError,
)
from src.evaluation.hallucination_detector import HallucinationDetector
from src.evaluation.nli_detector import (
    HuggingFaceNLI,
    NLIScorerProtocol,
    evaluate_answer_nli,
    get_nli_scorer,
)
from src.evaluation.schemas import (
    ConsistencyResult,
    Decision,
    GroundingResult,
    HallucinationReport,
    NLILabel,
    SentenceEvidence,
)
from src.evaluation.self_consistency import (
    evaluate_self_consistency,
    generate_n_answers,
)
from src.evaluation.text_utils import (
    extract_number_spans,
    extract_numbers,
    normalize_number,
    number_in_text,
    split_sentences,
)

__all__ = [
    "ConsistencyError",
    "ConsistencyResult",
    "Decision",
    "EvaluationError",
    "GroundingResult",
    "HallucinationDetector",
    "HallucinationReport",
    "HuggingFaceNLI",
    "NLILabel",
    "NLIModelError",
    "NLIScorerProtocol",
    "ScoreWeights",
    "SentenceEvidence",
    "build_report",
    "evaluate_answer_nli",
    "evaluate_grounding",
    "evaluate_self_consistency",
    "extract_number_spans",
    "extract_numbers",
    "generate_n_answers",
    "get_nli_scorer",
    "normalize_number",
    "number_in_text",
    "split_sentences",
]
