"""Document injection schemas — per-agent extra context."""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, model_validator


class DocumentSource(BaseModel):
    """A single document to inject into an agent's prompt.

    Provide exactly one of `path` (file on disk) or `text` (inline string).
    """

    path: str | None = None
    text: str | None = None
    description: str = ""  # optional label shown in the prompt header

    @model_validator(mode="after")
    def one_of_path_or_text(self) -> "DocumentSource":
        if self.path is None and self.text is None:
            raise ValueError("DocumentSource requires either 'path' or 'text'.")
        if self.path is not None and self.text is not None:
            raise ValueError("DocumentSource accepts 'path' OR 'text', not both.")
        return self

    def load(self) -> str:
        """Return the document content as a plain string."""
        if self.text is not None:
            return self.text
        p = Path(self.path)
        if not p.exists():
            raise FileNotFoundError(f"Document not found: {self.path}")
        return p.read_text(encoding="utf-8")


class AgentDocuments(BaseModel):
    """Maps document lists to specific agents (or globally to all agents).

    Any documents listed under `global_docs` are injected into every
    LLM-backed agent.  Per-agent lists are *additional* on top of that.
    """

    global_docs: list[DocumentSource] = []
    strategy_proposer: list[DocumentSource] = []
    philosophy_validator: list[DocumentSource] = []
    envelope_architect: list[DocumentSource] = []
    biomechanical_validator: list[DocumentSource] = []
    detailed_scheduler: list[DocumentSource] = []
    golden_thread_validator: list[DocumentSource] = []

    def for_agent(self, agent_name: str) -> list[DocumentSource]:
        """Return global docs + any docs specific to `agent_name`."""
        specific = getattr(self, agent_name, [])
        return self.global_docs + specific

    def build_context_block(self, agent_name: str) -> str:
        """Build a formatted markdown string ready to append to an LLM prompt."""
        docs = self.for_agent(agent_name)
        if not docs:
            return ""

        lines = ["\n\n---\n## Additional Reference Documents\n"]
        for i, doc in enumerate(docs, start=1):
            header = doc.description or f"Document {i}"
            lines.append(f"### {header}\n")
            try:
                lines.append(doc.load())
            except FileNotFoundError as exc:
                lines.append(f"[Could not load document: {exc}]")
            lines.append("\n")
        return "\n".join(lines)
