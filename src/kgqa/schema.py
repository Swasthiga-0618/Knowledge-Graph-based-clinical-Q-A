"""Knowledge-graph schema for ICMR Standard Treatment Workflows.

These Pydantic models are used both as the LLM's structured-output format
during extraction and as the in-memory representation of graph facts.
"""
from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field

EntityType = Literal[
    "Condition",        # disease / syndrome the STW is about (or a related one)
    "Symptom",          # reported by patient
    "Sign",             # found on examination
    "RedFlag",          # danger / warning sign that changes management
    "Investigation",    # lab test, imaging, bedside test
    "Drug",             # medicine (generic name)
    "Procedure",        # non-drug intervention (e.g. ORS, wound care, IV fluids)
    "Advice",           # counselling / lifestyle / follow-up instruction
    "Complication",
    "RiskFactor",
    "PatientGroup",     # children, pregnant women, elderly, ...
    "CareLevel",        # Primary (PHC), Secondary (CHC/DH), Tertiary
]

RelationType = Literal[
    "HAS_SYMPTOM",
    "HAS_SIGN",
    "HAS_RED_FLAG",
    "HAS_RISK_FACTOR",
    "HAS_COMPLICATION",
    "DIFFERENTIAL_DIAGNOSIS",
    "DIAGNOSED_BY",        # Condition -> Investigation
    "TREATED_WITH",        # Condition -> Drug | Procedure
    "CONTRAINDICATED_IN",  # Drug -> PatientGroup | Condition
    "ADVISE",              # Condition -> Advice
    "MANAGED_AT",          # Condition -> CareLevel
    "REFER_TO",            # Condition -> CareLevel (with criterion)
    "PREVENTED_BY",        # Condition -> Drug | Procedure | Advice
]


class Entity(BaseModel):
    name: str = Field(description="Canonical name, generic drug names, no dose in the name")
    type: EntityType
    aliases: list[str] = Field(default_factory=list, description="Abbreviations / synonyms used in the document")


class Relation(BaseModel):
    source: str = Field(description="Name of the source entity (must match an Entity.name)")
    relation: RelationType
    target: str = Field(description="Name of the target entity (must match an Entity.name)")
    # Qualifiers -- fill whichever the document states, leave null otherwise.
    line_of_treatment: Optional[str] = Field(None, description="first-line, second-line, alternative, adjunct, ...")
    dose: Optional[str] = None
    route: Optional[str] = None
    frequency: Optional[str] = None
    duration: Optional[str] = None
    care_level: Optional[str] = Field(None, description="Primary / Secondary / Tertiary, or facility name as written")
    patient_group: Optional[str] = Field(None, description="adults, children <5y, pregnancy, weight band, ...")
    condition_note: Optional[str] = Field(None, description="When this applies, e.g. 'if SpO2 < 94%', 'severe dehydration'")
    page: Optional[int] = Field(None, description="1-based page number in the PDF where this is stated")
    evidence: str = Field(description="Short verbatim snippet from the document supporting this relation")


class Extraction(BaseModel):
    primary_condition: str = Field(description="The main condition this workflow covers")
    entities: list[Entity]
    relations: list[Relation]
