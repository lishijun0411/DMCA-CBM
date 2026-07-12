from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Tuple


ConceptBank = Dict[str, List[str]]


def load_concept_bank(path: str | Path) -> ConceptBank:
    """Load an attribute-to-concepts mapping from JSON."""

    concept_path = Path(path)
    if not concept_path.exists():
        raise FileNotFoundError(f"Concept file not found: {concept_path}")
    if concept_path.suffix.lower() != ".json":
        raise ValueError("Concept files must be JSON in the public release.")

    with concept_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    return validate_concept_bank(data)


def validate_concept_bank(data: Mapping[str, Iterable[str]]) -> ConceptBank:
    """Validate and normalize a concept bank.

    The public code expects a dictionary shaped like:
    {"attribute name": ["concept value", ...], ...}
    """

    if not isinstance(data, Mapping) or not data:
        raise ValueError("Concept bank must be a non-empty mapping.")

    normalized: ConceptBank = {}
    for attribute, values in data.items():
        if not isinstance(attribute, str) or not attribute.strip():
            raise ValueError("Every concept attribute must be a non-empty string.")
        if isinstance(values, str) or not isinstance(values, Iterable):
            raise ValueError(f"Concept values for '{attribute}' must be a list of strings.")

        cleaned = [str(v).strip() for v in values if str(v).strip()]
        if not cleaned:
            raise ValueError(f"Concept attribute '{attribute}' has no valid values.")
        normalized[attribute.strip()] = cleaned

    return normalized


def flatten_concepts(concepts: Mapping[str, Iterable[str]]) -> Tuple[List[str], List[str]]:
    """Return flattened concept prompts and their attribute names."""

    values: List[str] = []
    attributes: List[str] = []
    for attribute, concept_values in concepts.items():
        for value in concept_values:
            attributes.append(attribute)
            values.append(value)
    return values, attributes


def prompted_concepts(concepts: Mapping[str, Iterable[str]]) -> List[str]:
    """Build the text prompts used by the model."""

    prompts: List[str] = []
    for attribute, concept_values in concepts.items():
        for value in concept_values:
            prompts.append(f"the {attribute} is {value}")
    return prompts
