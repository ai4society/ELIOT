"""Core literature models that do not depend on a retrieval provider."""

from dataclasses import dataclass
from datetime import date, datetime


@dataclass(frozen=True)
class Paper:
    """A scholarly paper normalized from any supported data source."""

    source: str
    source_id: str
    title: str
    authors: list[str]
    abstract: str
    published: datetime
    updated: datetime | None
    link: str
    pdf_link: str | None
    main_category: str
    categories: list[str]


@dataclass(frozen=True)
class SearchRequest:
    """The provider-neutral search capabilities exposed by Eliot's UI."""

    keywords: tuple[str, ...]
    start_date: date
    end_date: date
    sort_by: str
    category: str
    max_results: int
