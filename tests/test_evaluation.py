"""Tests du module evaluation : NLI, grounding, consistency, scorer, intégration."""

from __future__ import annotations

import pytest

from src.evaluation import (
    Decision,
    HallucinationDetector,
    HallucinationReport,
    NLILabel,
    ScoreWeights,
    build_report,
    evaluate_answer_nli,
    evaluate_grounding,
    evaluate_self_consistency,
    extract_numbers,
    normalize_number,
    number_in_text,
    split_sentences,
)
from src.generation import AnswerGenerator, GenerationContext
from src.ingestion.schemas import Chunk
from src.retrieval.schemas import RetrievalMethod, RetrievedChunk


def _wrap(chunks: list[Chunk]) -> list[RetrievedChunk]:
    return [
        RetrievedChunk(chunk=c, score=0.9 - 0.1 * i, rank=i, method=RetrievalMethod.HYBRID)
        for i, c in enumerate(chunks)
    ]


# ============================== text_utils ==============================


class TestTextUtils:

    def test_split_sentences_simple(self) -> None:
        s = split_sentences("Première phrase. Deuxième phrase ! Troisième ?")
        assert len(s) == 3

    def test_split_sentences_with_short_fragments(self) -> None:
        s = split_sentences("Bonjour M. Dupont. Comment ça va ?")
        # "M." court ne doit pas être une phrase à part entière
        assert all(len(x) > 5 for x in s)

    def test_normalize_french_number(self) -> None:
        assert normalize_number("1 234,56 €") == "1234.56"
        assert normalize_number("12 %") == "12"
        assert normalize_number("4.2 milliards") == "4.2"

    def test_extract_numbers_dedupe(self) -> None:
        nums = extract_numbers("Le résultat est 12% en 2023, soit 12% comme attendu.")
        assert nums.count("12") == 1

    def test_number_in_text_french_vs_english(self) -> None:
        assert number_in_text("1234.56", "Montant : 1 234,56 €.")
        assert number_in_text("12", "Le scope a baissé de 12 % cette année.")

    def test_number_in_text_negative(self) -> None:
        assert not number_in_text("99", "Aucun chiffre pertinent ici.")


# ============================== Citation grounding ==============================


class TestCitationGrounding:

    def test_grounding_full_match(self, sample_chunks: list[Chunk]) -> None:
        # sample_chunks[0] : "Scope 1 de 12% en 2023"
        # sample_chunks[1] : "Scope 3 représente 78%"
        text = "Le Scope 1 a baissé de 12% en 2023 [1]. Le Scope 3 représente 78% [2]."
        results, score = evaluate_grounding(text, _wrap(sample_chunks[:2]))
        # Les chiffres "12", "2023", "78" doivent être trouvés
        found_in_cited = [r for r in results if r.found_in_cited]
        assert len(found_in_cited) >= 2
        assert score >= 0.5

    def test_grounding_invented_number(self, sample_chunks: list[Chunk]) -> None:
        text = "Le résultat est de 999 milliards [1]."
        results, score = evaluate_grounding(text, _wrap(sample_chunks[:1]))
        assert results
        assert results[0].found_in_cited is False
        assert score == 0.0

    def test_grounding_no_numbers(self, sample_chunks: list[Chunk]) -> None:
        text = "La réponse est purement qualitative [1]."
        results, score = evaluate_grounding(text, _wrap(sample_chunks[:1]))
        assert results == []
        assert score == 1.0

    def test_grounding_wrong_chunk_cited(self, sample_chunks: list[Chunk]) -> None:
        # On cite [2] mais le 12% est dans [1]
        text = "Le Scope 1 a baissé de 12% en 2023 [2]."
        results, score = evaluate_grounding(text, _wrap(sample_chunks[:2]))
        assert results[0].found_in_cited is False
        # 12% est néanmoins présent dans un chunk fourni (chunk 1)
        assert results[0].found_in_any_chunk is True


# ============================== NLI (avec scorer mocké) ==============================


class FakeNLI:
    """Stub : retourne un score d'entailment fixe par paire (premise, hypothesis)."""

    def __init__(
        self,
        default_entailment: float = 0.8,
        per_pair: dict[tuple[str, str], float] | None = None,
    ) -> None:
        self.default = default_entailment
        self.per_pair = per_pair or {}
        self.calls: list[tuple[str, str]] = []

    def score_pairs(self, pairs):  # type: ignore[no-untyped-def]
        out = []
        for premise, hypothesis in pairs:
            self.calls.append((premise, hypothesis))
            ent = self.per_pair.get((premise, hypothesis), self.default)
            out.append(
                {
                    "entailment": ent,
                    "neutral": (1.0 - ent) / 2,
                    "contradiction": (1.0 - ent) / 2,
                }
            )
        return out


class TestNLI:

    def test_nli_global_score_high(self, sample_chunks: list[Chunk]) -> None:
        text = "Le Scope 1 a baissé de 12% en 2023 [1]."
        scorer = FakeNLI(default_entailment=0.95)
        evidence, score = evaluate_answer_nli(text, _wrap(sample_chunks[:1]), scorer)
        assert score > 0.9
        assert all(e.is_supported for e in evidence)
        assert evidence[0].nli_label == NLILabel.ENTAILMENT.value

    def test_nli_low_score_marks_unsupported(self, sample_chunks: list[Chunk]) -> None:
        scorer = FakeNLI(default_entailment=0.1)
        text = "Affirmation farfelue [1]."
        evidence, score = evaluate_answer_nli(text, _wrap(sample_chunks[:1]), scorer)
        assert score < 0.3
        assert all(not e.is_supported for e in evidence)

    def test_nli_focus_on_cited_chunks(self, sample_chunks: list[Chunk]) -> None:
        # On cible spécifiquement la paire (chunk[0], sentence) avec entailment haut
        chunks = _wrap(sample_chunks[:3])
        sentence = "Le Scope 1 a baissé de 12% [1]."
        per_pair = {(chunks[0].chunk.text, sentence): 0.99}
        scorer = FakeNLI(default_entailment=0.0, per_pair=per_pair)
        evidence, _ = evaluate_answer_nli(sentence, chunks, scorer)
        # Comme [1] est cité, on n'évalue que vs chunk[0]
        assert all(c[0] == chunks[0].chunk.text for c in scorer.calls)
        assert evidence[0].best_chunk_id == chunks[0].chunk.chunk_id

    def test_nli_no_chunks(self) -> None:
        scorer = FakeNLI()
        evidence, score = evaluate_answer_nli("Texte.", [], scorer)
        assert evidence == []
        assert score == 0.0


# ============================== Self-consistency ==============================


class TestSelfConsistency:

    def test_consistency_identical_answers(self) -> None:
        answers = ["Le revenu est 100 M€."] * 3
        result = evaluate_self_consistency(answers)
        assert result.number_jaccard == 1.0
        assert result.consistency_score == 1.0

    def test_consistency_divergent_answers(self) -> None:
        answers = [
            "Le revenu est 100 M€.",
            "Le revenu est 200 M€.",
            "Le revenu est 300 M€.",
        ]
        result = evaluate_self_consistency(answers)
        assert result.number_jaccard == 0.0  # aucun nombre commun
        assert result.consistency_score < 0.5

    def test_consistency_with_embeddings(self, fake_embeddings) -> None:  # type: ignore[no-untyped-def]
        answers = ["Scope 1 baisse de 12%.", "Scope 1 baisse de 12% en 2023."]
        result = evaluate_self_consistency(answers, embeddings=fake_embeddings)
        assert 0.0 <= result.consistency_score <= 1.0

    def test_consistency_empty_raises(self) -> None:
        with pytest.raises(Exception):
            evaluate_self_consistency([])


# ============================== build_report (scorer) ==============================


class TestConfidenceScorer:

    def test_high_scores_accept(self) -> None:
        report = build_report(
            sentence_evidence=[],
            nli_score=0.9,
            grounding_results=[],
            grounding_score=1.0,
            consistency=None,
        )
        assert report.decision == Decision.ACCEPT.value
        assert report.confidence > 0.85

    def test_low_nli_warns(self, sample_chunks: list[Chunk]) -> None:
        report = build_report(
            sentence_evidence=[],
            nli_score=0.2,
            grounding_results=[],
            grounding_score=1.0,
            consistency=None,
        )
        assert report.confidence < 0.7
        assert report.reasons

    def test_low_confidence_rejects(self) -> None:
        report = build_report(
            sentence_evidence=[],
            nli_score=0.1,
            grounding_results=[],
            grounding_score=0.1,
            consistency=None,
            confidence_threshold=0.5,
        )
        assert report.decision == Decision.REJECT.value
        assert report.confidence < 0.5

    def test_weights_normalize(self) -> None:
        w = ScoreWeights(nli=2.0, grounding=2.0, consistency=1.0)
        n, g, c = w.normalized()
        assert abs(n + g + c - 1.0) < 1e-6

    def test_suspicious_passages_collected(self, sample_chunks: list[Chunk]) -> None:
        text = "Le revenu est 999 [1]."
        grounding, gscore = evaluate_grounding(text, _wrap(sample_chunks[:1]))
        report = build_report(
            sentence_evidence=[],
            nli_score=0.9,
            grounding_results=grounding,
            grounding_score=gscore,
            consistency=None,
        )
        assert report.suspicious_passages
        assert report.decision in {Decision.WARN.value, Decision.REJECT.value}


# ============================== HallucinationDetector ==============================


class TestHallucinationDetector:

    def test_detector_high_confidence(self, sample_chunks: list[Chunk]) -> None:
        det = HallucinationDetector(nli_scorer=FakeNLI(default_entailment=0.95))
        text = "Le Scope 1 a baissé de 12% en 2023 [1]."
        report = det.evaluate(text, _wrap(sample_chunks[:1]))
        assert isinstance(report, HallucinationReport)
        assert report.confidence > 0.7
        assert report.decision in {Decision.ACCEPT.value, Decision.WARN.value}

    def test_detector_low_confidence(self, sample_chunks: list[Chunk]) -> None:
        det = HallucinationDetector(nli_scorer=FakeNLI(default_entailment=0.05))
        text = "Affirmation inventée 999 milliards [1]."
        report = det.evaluate(text, _wrap(sample_chunks[:1]))
        assert report.confidence < 0.5
        assert report.suspicious_passages
        assert report.decision == Decision.REJECT.value


# ============================== Integration AnswerGenerator + Evaluator ==============================


class FakeLLM:
    def __init__(self, response: str) -> None:
        self.response = response
        self.calls = 0

    def invoke(self, prompt: str) -> str:
        self.calls += 1
        return self.response

    def stream(self, prompt: str):  # type: ignore[no-untyped-def]
        yield self.response


class TestAnswerGeneratorWithEvaluator:

    def test_evaluator_updates_confidence(self, sample_chunks: list[Chunk]) -> None:
        llm = FakeLLM("Le Scope 1 a baissé de 12% en 2023 [1].")
        det = HallucinationDetector(nli_scorer=FakeNLI(default_entailment=0.9))
        gen = AnswerGenerator(llm=llm, evaluator=det)
        ans = gen.generate(
            GenerationContext(question="Q?", chunks=_wrap(sample_chunks[:2]))
        )
        assert ans.hallucination_score is not None
        assert "hallucination_report" in ans.metadata

    def test_evaluator_rejects_low_confidence(
        self, sample_chunks: list[Chunk], monkeypatch
    ) -> None:  # type: ignore[no-untyped-def]
        from src.config.settings import settings as global_settings

        monkeypatch.setattr(global_settings, "confidence_threshold", 0.95)
        monkeypatch.setattr(global_settings, "refuse_below_confidence", True)

        llm = FakeLLM("Réponse douteuse [1].")
        det = HallucinationDetector(nli_scorer=FakeNLI(default_entailment=0.05))
        gen = AnswerGenerator(llm=llm, evaluator=det)
        ans = gen.generate(
            GenerationContext(question="Q?", chunks=_wrap(sample_chunks[:1]))
        )
        assert ans.no_answer is True
        assert "Confiance insuffisante" in (ans.refusal_reason or "")

    def test_self_consistency_runs_n_times(self, sample_chunks: list[Chunk]) -> None:
        llm = FakeLLM("Scope 1 baisse de 12% [1].")
        det = HallucinationDetector(nli_scorer=FakeNLI(default_entailment=0.9))
        gen = AnswerGenerator(llm=llm, evaluator=det, run_self_consistency=True)
        ans = gen.generate(
            GenerationContext(question="Q?", chunks=_wrap(sample_chunks[:1]))
        )
        # 1 appel pour la réponse principale + N appels pour la consistency
        from src.config.settings import settings as gs

        assert llm.calls == 1 + gs.hallucination_self_consistency_n
        report = ans.metadata["hallucination_report"]
        assert report["consistency"] is not None
