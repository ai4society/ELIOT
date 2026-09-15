"""Provider-independent literature search application service."""

from typing import Sequence

from domain.models import Paper, SearchRequest
from sources.base import LiteratureSource


class LiteratureSearchService:
    """Expose a stable application boundary around a configured source."""

    def __init__(self, source: LiteratureSource):
        self.source = source

    @property
    def source_name(self) -> str:
        return self.source.name

    @property
    def attribution(self) -> str:
        return self.source.attribution

    def categories(self) -> Sequence[str]:
        return self.source.categories()

    def search(self, request: SearchRequest) -> list[Paper]:
        return self.source.search(request)
