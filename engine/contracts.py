"""JSON contracts shared by inference, repair and evaluation."""
from pydantic import BaseModel, ConfigDict, Field


class Record(BaseModel):
    model_config = ConfigDict(strict=True)


class Metadata(Record):
    title: str
    doc_id: str
    source_mode: str
    total_chars: int = Field(ge=0)


class Match(Record):
    clause_id: str
    heading: str
    summary: str


class Ref(Record):
    iso_id: str
    title: str


class Standard(Ref):
    similarity_score: float
    matched_clauses: list[Match]


class Section(Record):
    section_id: str
    original_heading: str
    inferred_role: str
    raw_text: str
    estimated_tokens: int
    top_section_iso_ids: list[str]


class Paper(Record):
    metadata: Metadata
    ranked_standards: list[Standard]
    sections: list[Section]
    references: list[str]


class Term(Record):
    term: str
    definition: str


class Subclause(Record):
    heading: str = Field(min_length=1)
    body: str = Field(min_length=1)


class Clause(Record):
    clause_title: str = Field(min_length=1)
    grounded_iso_ref: str
    subclauses: list[Subclause] = Field(min_length=1)


class Draft(Record):
    reasoning_trace: str
    scope: str
    introduction: str
    normative_references: list[Ref]
    terms_and_definitions: list[Term]
    technical_clauses: list[Clause]
