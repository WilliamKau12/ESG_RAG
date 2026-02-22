"""Dataset Q/R pour l'évaluation du système RAG.

Format simple, pensé pour des rapports financiers/ESG :
- ``question`` : la question à poser
- ``expected_numbers`` : nombres clés que la réponse correcte doit contenir
- ``expected_chunks_contain`` : mots-clés attendus dans les chunks récupérés
- ``ground_truth`` : réponse de référence (optionnelle, utile pour RAGAS)
- ``filters`` : filtres metadata éventuels
"""

from __future__ import annotations

import json
from pathlib import Path

from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATASET_PATH = PROJECT_ROOT / "data" / "eval" / "totalacme_fr.json"


class EvalExample(BaseModel):
    """Une paire Q/R d'évaluation."""

    question: str
    ground_truth: str | None = None
    expected_numbers: list[str] = Field(default_factory=list)
    expected_keywords: list[str] = Field(
        default_factory=list,
        description="Mots-clés attendus dans la réponse (insensible à la casse)",
    )
    expected_chunks_contain: list[str] = Field(
        default_factory=list,
        description="Mots-clés attendus dans au moins un chunk récupéré",
    )
    filters: dict[str, str | int | bool] = Field(default_factory=dict)
    must_answer: bool = Field(
        default=True,
        description="Faux si l'on s'attend à un refus (ex : question hors corpus)",
    )


class EvalDataset(BaseModel):
    name: str
    description: str = ""
    examples: list[EvalExample] = Field(default_factory=list)

    def __len__(self) -> int:
        return len(self.examples)

    @classmethod
    def from_json(cls, path: Path | str) -> EvalDataset:
        path = Path(path)
        data = json.loads(path.read_text(encoding="utf-8"))
        return cls.model_validate(data)

    def to_json(self, path: Path | str) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(self.model_dump(), ensure_ascii=False, indent=2), encoding="utf-8"
        )


def get_sample_totalacme_dataset() -> EvalDataset:
    """Dataset minimal aligné sur le PDF synthétique TotalAcme 2023 (ESG)."""
    return EvalDataset(
        name="totalacme_fr_v1",
        description=(
            "Dataset d'évaluation construit sur un rapport ESG synthétique "
            "(TotalAcme S.A., exercice 2023). Cinq questions couvrant Scope 1/3, "
            "diversité, framework climatique et trajectoire neutralité carbone."
        ),
        examples=[
            EvalExample(
                question="Quelle a été la baisse des émissions Scope 1 de TotalAcme en 2023 ?",
                ground_truth="Les émissions Scope 1 ont baissé de 12% en 2023.",
                expected_numbers=["12"],
                expected_keywords=["Scope 1", "2023"],
                expected_chunks_contain=["Scope 1", "12"],
                filters={"company": "TotalAcme S.A"},
            ),
            EvalExample(
                question="Quelle part représente le Scope 3 dans les émissions de TotalAcme ?",
                ground_truth="Le Scope 3 représente 78% de l'empreinte carbone.",
                expected_numbers=["78"],
                expected_keywords=["Scope 3"],
                expected_chunks_contain=["Scope 3", "78"],
            ),
            EvalExample(
                question="Quel pourcentage de femmes au management TotalAcme a-t-il atteint en 2023 ?",
                ground_truth="42% de femmes au management en 2023.",
                expected_numbers=["42"],
                expected_keywords=["femmes", "management"],
                expected_chunks_contain=["42", "femmes"],
            ),
            EvalExample(
                question="Quel framework de reporting climatique est appliqué par TotalAcme ?",
                ground_truth="TotalAcme applique le cadre TCFD pour le reporting climatique.",
                expected_numbers=[],
                expected_keywords=["TCFD"],
                expected_chunks_contain=["TCFD"],
            ),
            EvalExample(
                question="Quelle est la cible de neutralité carbone de TotalAcme ?",
                ground_truth="L'objectif de neutralité carbone est fixé à l'horizon 2050.",
                expected_numbers=["2050"],
                expected_keywords=["neutralité", "carbone"],
                expected_chunks_contain=["2050"],
            ),
        ],
    )


def get_sample_out_of_scope_examples() -> list[EvalExample]:
    """Exemples utiles pour vérifier que le système refuse les questions hors corpus."""
    return [
        EvalExample(
            question="Quel est le chiffre d'affaires de Microsoft en 2024 ?",
            ground_truth=None,
            expected_numbers=[],
            expected_keywords=[],
            expected_chunks_contain=[],
            must_answer=False,
        ),
    ]
