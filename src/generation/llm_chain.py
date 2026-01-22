"""Wrapper LLM (Ollama via langchain-ollama) + orchestration de la génération."""

from __future__ import annotations

from collections.abc import Iterator
from typing import TYPE_CHECKING, Protocol

from src.config.logging import get_logger
from src.config.settings import settings
from src.generation.citation_manager import (
    has_unsourced_numbers,
    map_citations,
    replace_inline_markers,
)
from src.generation.exceptions import LLMUnavailableError
from src.generation.prompts import (
    REFUSAL_MESSAGE_FR,
    REFUSAL_TOKEN,
    build_prompt,
    domain_for_chunks,
)
from src.generation.schemas import (
    AnswerDomain,
    GeneratedAnswer,
    GenerationContext,
)
from src.retrieval.schemas import RetrievedChunk

if TYPE_CHECKING:
    from src.evaluation.hallucination_detector import HallucinationDetector

logger = get_logger(__name__)


class LLMProtocol(Protocol):
    """Interface minimale pour un LLM compatible avec le pipeline RAG."""

    def invoke(self, prompt: str) -> str: ...
    def stream(self, prompt: str) -> Iterator[str]: ...


class OllamaLLM:
    """Wrapper paresseux autour de ChatOllama (langchain-ollama)."""

    def __init__(
        self,
        model: str | None = None,
        base_url: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        timeout: int | None = None,
    ) -> None:
        self.model = model or settings.llm_model
        self.base_url = base_url or settings.ollama_base_url
        self.temperature = temperature if temperature is not None else settings.llm_temperature
        self.max_tokens = max_tokens or settings.llm_max_tokens
        self.timeout = timeout or settings.llm_timeout
        self._client: object | None = None

    def _load(self) -> object:
        if self._client is not None:
            return self._client
        try:
            from langchain_ollama import ChatOllama
        except ImportError as exc:  # pragma: no cover
            raise LLMUnavailableError("langchain-ollama n'est pas installé") from exc
        logger.info("llm.load", model=self.model, base_url=self.base_url)
        try:
            self._client = ChatOllama(
                model=self.model,
                base_url=self.base_url,
                temperature=self.temperature,
                num_predict=self.max_tokens,
                timeout=self.timeout,
            )
        except Exception as exc:
            raise LLMUnavailableError(f"Échec d'initialisation Ollama: {exc}") from exc
        return self._client

    def invoke(self, prompt: str) -> str:
        client = self._load()
        try:
            from langchain_core.messages import HumanMessage

            response = client.invoke([HumanMessage(content=prompt)])  # type: ignore[attr-defined]
        except Exception as exc:
            raise LLMUnavailableError(
                f"Échec d'appel Ollama (vérifie que `ollama serve` tourne et que "
                f"le modèle '{self.model}' est téléchargé) : {exc}"
            ) from exc
        return getattr(response, "content", str(response))

    def stream(self, prompt: str) -> Iterator[str]:
        client = self._load()
        from langchain_core.messages import HumanMessage

        for chunk in client.stream([HumanMessage(content=prompt)]):  # type: ignore[attr-defined]
            yield getattr(chunk, "content", str(chunk))


def get_llm() -> LLMProtocol:
    """Factory pour le LLM configuré."""
    return OllamaLLM()


# ---------------------- Génération orchestrée ----------------------


class AnswerGenerator:
    """Génère une `GeneratedAnswer` complète à partir d'une question et de chunks.

    Si un ``evaluator`` est fourni, la détection d'hallucinations est exécutée
    automatiquement après la génération et la `confidence` initiale est
    remplacée par la valeur calculée. Si la décision est ``reject`` et que
    ``settings.refuse_below_confidence`` est vrai, la réponse est convertie
    en refus.
    """

    def __init__(
        self,
        llm: LLMProtocol | None = None,
        evaluator: HallucinationDetector | None = None,
        run_self_consistency: bool = False,
    ) -> None:
        self._llm = llm
        self.evaluator = evaluator
        self.run_self_consistency = run_self_consistency

    @property
    def llm(self) -> LLMProtocol:
        if self._llm is None:
            self._llm = get_llm()
        return self._llm

    def generate(self, context: GenerationContext) -> GeneratedAnswer:
        """Pipeline complet : prompt → LLM → parsing citations → réponse."""
        if not context.chunks:
            return GeneratedAnswer(
                question=context.question,
                no_answer=True,
                refusal_reason="Aucun extrait pertinent trouvé pour cette question.",
                answer=REFUSAL_MESSAGE_FR,
                answer_with_sources=REFUSAL_MESSAGE_FR,
                domain=context.domain,
            )

        domain = (
            context.domain
            if context.domain != AnswerDomain.GENERAL
            else domain_for_chunks(context.chunks)
        )
        numbered = context.chunks[: context.max_chunks]
        prompt = build_prompt(context.question, numbered, domain=domain, max_chunks=context.max_chunks)

        logger.info(
            "generation.start",
            question=context.question[:80],
            n_chunks=len(numbered),
            domain=domain,
        )

        raw = self.llm.invoke(prompt).strip()

        # ---- Refus explicite du modèle ----
        if REFUSAL_TOKEN in raw[:200]:
            return GeneratedAnswer(
                question=context.question,
                no_answer=True,
                refusal_reason="Le modèle a indiqué qu'aucun extrait ne permettait de répondre.",
                answer=REFUSAL_MESSAGE_FR,
                answer_with_sources=REFUSAL_MESSAGE_FR,
                domain=domain,
                raw_llm_response=raw,
                metadata={"n_chunks_used": len(numbered)},
            )

        citations, invalid_ids = map_citations(raw, numbered)
        used_ids = sorted({c.chunk_id for c in citations})
        answer_with_sources = replace_inline_markers(raw, citations)

        unsourced = has_unsourced_numbers(raw)
        warnings: list[str] = []
        if invalid_ids:
            warnings.append(f"citations invalides ignorées: {invalid_ids}")
        if unsourced:
            warnings.append("au moins un chiffre apparaît sans citation [N] dans sa phrase")

        # Heuristique baseline (utilisée si pas d'evaluator)
        confidence = 1.0
        if not citations:
            confidence -= 0.5
        if unsourced:
            confidence -= 0.2
        if invalid_ids:
            confidence -= 0.1 * len(invalid_ids)
        confidence = max(0.0, min(1.0, confidence))

        answer = GeneratedAnswer(
            question=context.question,
            answer=raw,
            answer_with_sources=answer_with_sources,
            citations=citations,
            used_chunk_ids=used_ids,
            no_answer=False,
            domain=domain,
            raw_llm_response=raw,
            confidence=confidence,
            metadata={
                "n_chunks_used": len(numbered),
                "n_citations": len(citations),
                "invalid_citation_ids": invalid_ids,
                "warnings": warnings,
            },
        )

        if self.evaluator is not None:
            answer = self._apply_evaluation(answer, raw, numbered, prompt)

        return answer

    def _apply_evaluation(
        self,
        answer: GeneratedAnswer,
        raw: str,
        numbered: list[RetrievedChunk],
        prompt: str,
    ) -> GeneratedAnswer:
        """Lance la détection d'hallucinations et met à jour la réponse."""
        assert self.evaluator is not None
        consistency = None
        if self.run_self_consistency:
            consistency = self.evaluator.run_self_consistency(prompt, self.llm.invoke)
        report = self.evaluator.evaluate(raw, numbered, consistency=consistency)

        answer.confidence = report.confidence
        answer.hallucination_score = report.hallucination_score
        answer.metadata["hallucination_report"] = report.model_dump(mode="json")

        if (
            report.decision_label == "reject"
            and settings.refuse_below_confidence
        ):
            answer.no_answer = True
            answer.refusal_reason = (
                f"Confiance insuffisante ({report.confidence:.2f}). "
                f"Raisons : {', '.join(report.reasons) or 'inconnues'}."
            )
            answer.answer_with_sources = REFUSAL_MESSAGE_FR
        return answer


def generate_answer(
    question: str,
    chunks: list[RetrievedChunk],
    *,
    llm: LLMProtocol | None = None,
    evaluator: HallucinationDetector | None = None,
    domain: AnswerDomain = AnswerDomain.GENERAL,
    max_chunks: int = 5,
) -> GeneratedAnswer:
    """Helper fonctionnel équivalent à `AnswerGenerator.generate`."""
    return AnswerGenerator(llm=llm, evaluator=evaluator).generate(
        GenerationContext(
            question=question,
            chunks=chunks,
            domain=domain,
            max_chunks=max_chunks,
        )
    )
