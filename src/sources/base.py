"""Contract implemented by scholarly literature sources."""

from typing import Protocol, Sequence

from domain.models import Paper, SearchRequest


class LiteratureSource(Protocol):
    """Minimum retrieval interface consumed by the application service."""

    @property
    def name(self) -> str: ...

    @property
    def attribution(self) -> str: ...

    def categories(self) -> Sequence[str]: ...

    def search(self, request: SearchRequest) -> list[Paper]: ...
