"""Module evaluation : détection d'hallucinations + scoring de confiance + benchmark."""

from src.evaluation.benchmark import (
    BenchmarkRunner,
    build_default_runner,
    export_report,
)
from src.evaluation.citation_grounding import evaluate_grounding
from src.evaluation.confidence_scorer import ScoreWeights, build_report
from src.evaluation.dataset import (
    DEFAULT_DATASET_PATH,
    EvalDataset,
    EvalExample,
    get_sample_totalacme_dataset,
)
from src.evaluation.exceptions import (
    ConsistencyError,
    EvaluationError,
    NLIModelError,
)
from src.evaluation.hallucination_detector import HallucinationDetector
from src.evaluation.metrics import (
    AggregateMetrics,
    ExampleResult,
    aggregate,
    citation_validity,
    context_recall,
    decision_accuracy,
    keyword_recall,
    number_recall,
    retrieval_hit,
    score_example,
)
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
    "DEFAULT_DATASET_PATH",
    "AggregateMetrics",
    "BenchmarkRunner",
    "ConsistencyError",
    "ConsistencyResult",
    "Decision",
    "EvalDataset",
    "EvalExample",
    "EvaluationError",
    "ExampleResult",
    "GroundingResult",
    "HallucinationDetector",
    "HallucinationReport",
    "HuggingFaceNLI",
    "NLILabel",
    "NLIModelError",
    "NLIScorerProtocol",
    "ScoreWeights",
    "SentenceEvidence",
    "aggregate",
    "build_default_runner",
    "build_report",
    "citation_validity",
    "context_recall",
    "decision_accuracy",
    "evaluate_answer_nli",
    "evaluate_grounding",
    "evaluate_self_consistency",
    "export_report",
    "extract_number_spans",
    "extract_numbers",
    "generate_n_answers",
    "get_nli_scorer",
    "get_sample_totalacme_dataset",
    "keyword_recall",
    "normalize_number",
    "number_in_text",
    "number_recall",
    "retrieval_hit",
    "score_example",
    "split_sentences",
]
