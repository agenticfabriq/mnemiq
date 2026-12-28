from pydantic import BaseModel, Field


class MeasureExpr(BaseModel):
    expr: str
    source: str


class CodedValue(BaseModel):
    code: str
    # None until semantic enrichment assigns it: structural profiling can observe that a
    # code exists, but only the semantic pass can say what it means.
    meaning: str | None = None
    # Provenance of `meaning`: "ontology" | "correlated" | "lookup" | "certified" | "dictionary" | None.
    source: str | None = None
    # The id of the column a "correlated" or "lookup" meaning was read from: a value of that column, kept on another, so
    # it is kept only while that column is not personal. None on every other meaning, and on one an engine before the
    # field stored.
    read_from: str | None = None


class JoinKey(BaseModel):
    left: str = Field(description="a column of the relationship's `from` table, as the table spells it, unqualified")
    right: str = Field(description="a column of the relationship's `to` table, as the table spells it, unqualified")
