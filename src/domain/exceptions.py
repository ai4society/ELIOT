"""Provider-neutral errors exposed to Eliot's application layer."""


class LiteratureSourceError(Exception):
    """Base error raised by a literature source."""


class SourceRateLimitedError(LiteratureSourceError):
    """Raised when a source rejects a request because of rate limiting."""


class SourceUnavailableError(LiteratureSourceError):
    """Raised when a source cannot complete a request."""


class InvalidSearchRequestError(LiteratureSourceError):
    """Base error for invalid provider-neutral search input."""


class InvalidCategoryError(InvalidSearchRequestError):
    """Raised when the selected category is not supported by the source."""


class InvalidKeywordError(InvalidSearchRequestError):
    """Raised when the keyword input is empty or malformed."""


class InvalidDateRangeError(InvalidSearchRequestError):
    """Raised when the end date precedes the start date."""


class TooManyKeywordsError(InvalidSearchRequestError):
    """Raised when a request contains more keywords than the source supports."""
