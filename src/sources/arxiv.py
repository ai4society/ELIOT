"""arXiv implementation of Eliot's literature-source contract."""

import json
import logging
import os
from datetime import datetime
from pathlib import Path
from typing import Sequence
import requests
from requests import utils

import arxiv
from arxivql import Query, Taxonomy as T
from arxivql.taxonomy import categories_by_id

from domain.exceptions import (
    InvalidCategoryError,
    InvalidDateRangeError,
    InvalidKeywordError,
    SourceRateLimitedError,
    SourceUnavailableError,
    TooManyKeywordsError,
)
from domain.models import Paper, SearchRequest


MAXIMUM_KEYWORDS_ALLOWED = 12

# Display names intentionally remain unchanged so the existing UI is preserved.
ARXIV_CATEGORIES = {
    "Computer Science": T.cs.AI,
    "Mathematics": T.math,
    "Physics": [
        T.astro_ph,
        T.cond_mat,
        T.gr_qc,
        T.hep_ex,
        T.hep_lat,
        T.hep_ph,
        T.hep_th,
        T.math_ph,
        T.nlin,
        T.nucl_ex,
        T.nucl_th,
        T.physics,
        T.quant_ph,
    ],
    "Statistics": T.stat,
    "Electrical Eng. & Systems Sci.": T.eess,
    "Quantitative Biology": T.q_bio,
    "Quantitative Finance": T.q_fin.CP,
    "Economics": T.econ,
}


def _configure_logging() -> None:
    """Preserve the existing local and Streamlit logging behavior."""

    config_path = Path(__file__).parents[1] / "config.json"
    with config_path.open() as config_file:
        config = json.load(config_file)

    base_dir = Path(
        os.environ.get("ARXIV_SEARCHER_BASE_DIR", str(config_path.parent))
    )
    log_dir = base_dir / config["log_dir"]
    log_dir.mkdir(parents=True, exist_ok=True)

    root_logger = logging.getLogger()
    root_logger.setLevel(logging.INFO)
    log_path = log_dir / f"arxiv_searcher_{datetime.now():%Y%m%d}.log"

    if not any(
        isinstance(handler, logging.FileHandler)
        and Path(handler.baseFilename) == log_path
        for handler in root_logger.handlers
    ):
        formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
        file_handler = logging.FileHandler(log_path)
        file_handler.setFormatter(formatter)
        root_logger.addHandler(file_handler)

        stream_handler = logging.StreamHandler()
        stream_handler.setFormatter(formatter)
        root_logger.addHandler(stream_handler)


_configure_logging()


def build_arxiv_query(keywords: Sequence[str], category: str) -> Query:
    """Translate provider-neutral keyword/category values to arXivQL."""

    if category not in ARXIV_CATEGORIES:
        raise InvalidCategoryError(
            f"Invalid arxiv category. Categories available: {ARXIV_CATEGORIES.keys()}"
        )

    keyword_query = None
    for keyword in keywords:
        keyword = keyword.strip()
        if not keyword:
            continue

        try:
            clause = Query.all(keyword)
        except ValueError as error:
            logging.warning("Skipping malformed keyword: '%s'", keyword)
            raise InvalidKeywordError(
                "Keyword with double quotes or parentheses are not allowed."
            ) from error

        keyword_query = clause if keyword_query is None else keyword_query & clause

    if keyword_query is None:
        raise InvalidKeywordError("At least one keyword must be provided")

    return Query.category(ARXIV_CATEGORIES[category]) & keyword_query


class ArxivSource:
    """Retrieve papers from arXiv and normalize them into domain models."""

    name = "arXiv"
    attribution = "Thank you to arXiv for use of its open access interoperability."

    def categories(self) -> Sequence[str]:
        return tuple(ARXIV_CATEGORIES)

    def search(self, request: SearchRequest) -> list[Paper]:
        if request.end_date < request.start_date:
            raise InvalidDateRangeError(
                "End Date must be greater than or equal to Start Date"
            )

        keywords = tuple(keyword.strip() for keyword in request.keywords)
        if not any(keywords):
            raise InvalidKeywordError("At least one keyword must be provided")
        if len(keywords) > MAXIMUM_KEYWORDS_ALLOWED:
            raise TooManyKeywordsError(
                f"Too many keywords provided ({len(keywords)}). "
                f"Maximum allowed is {MAXIMUM_KEYWORDS_ALLOWED}."
            )

        logging.info("Querying arXiv for papers.")
        query = build_arxiv_query(keywords, request.category)
        query &= Query.submitted_date(request.start_date, request.end_date)

        logging.info("Keywords for filtering: %s", keywords)
        logging.info("Date Range: %s - %s", request.start_date, request.end_date)
        logging.info("Query being used: %s\n", query)

        client = arxiv.Client(page_size=300, delay_seconds=3, num_retries=2)
        arxiv_search = arxiv.Search(
            query=str(query),
            max_results=request.max_results,
            sort_by=(
                arxiv.SortCriterion.Relevance
                if request.sort_by == "relevance"
                else arxiv.SortCriterion.SubmittedDate
            ),
        )

        try:
            return [self._to_paper(result) for result in client.results(arxiv_search)]
        except Exception as error:
            error_text = str(error)
            if "Too Many Requests" in error_text or "429" in error_text:
                logging.warning("ArXiv returned 429 (rate limited).")
                raise SourceRateLimitedError(
                    "Error fetching papers: Too Many Requests"
                ) from error

            logging.error("ArXiv Fetching Error details: %s", error)
            raise SourceUnavailableError("Error fetching papers") from error

    def _to_paper(self, result: arxiv.Result) -> Paper:
        return Paper(
            source=self.name,
            source_id=result.get_short_id(),
            title=result.title,
            authors=[author.name for author in result.authors],
            abstract=result.summary,
            published=result.published,
            updated=result.updated,
            link=result.entry_id,
            pdf_link=result.pdf_url,
            main_category=categories_by_id[result.primary_category].name,
            categories=[categories_by_id[category].name for category in result.categories],
        )
