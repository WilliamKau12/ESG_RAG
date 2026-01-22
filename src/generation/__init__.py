"""Module generation : prompts, citations, LLM chain (Ollama)."""

from src.generation.citation_manager import (
    extract_citation_ids,
    has_unsourced_numbers,
    map_citations,
    replace_inline_markers,
)
from src.generation.exceptions import (
    CitationError,
    GenerationError,
    LLMTimeoutError,
    LLMUnavailableError,
)
from src.generation.llm_chain import (
    AnswerGenerator,
    LLMProtocol,
    OllamaLLM,
    generate_answer,
    get_llm,
)
from src.generation.prompts import (
    REFUSAL_MESSAGE_FR,
    REFUSAL_TOKEN,
    build_context_block,
    build_prompt,
    domain_for_chunks,
    format_chunk_for_prompt,
)
from src.generation.schemas import (
    AnswerDomain,
    Citation,
    GeneratedAnswer,
    GenerationContext,
)

__all__ = [
    "REFUSAL_MESSAGE_FR",
    "REFUSAL_TOKEN",
    "AnswerDomain",
    "AnswerGenerator",
    "Citation",
    "CitationError",
    "GeneratedAnswer",
    "GenerationContext",
    "GenerationError",
    "LLMProtocol",
    "LLMTimeoutError",
    "LLMUnavailableError",
    "OllamaLLM",
    "build_context_block",
    "build_prompt",
    "domain_for_chunks",
    "extract_citation_ids",
    "format_chunk_for_prompt",
    "generate_answer",
    "get_llm",
    "has_unsourced_numbers",
    "map_citations",
    "replace_inline_markers",
]
