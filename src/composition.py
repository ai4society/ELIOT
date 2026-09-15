"""Construct Eliot's application services and concrete dependencies."""

from services.literature_search import LiteratureSearchService
from sources.arxiv import ArxivSource


search_service = LiteratureSearchService(ArxivSource())
