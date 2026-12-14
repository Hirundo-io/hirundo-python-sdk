class HirundoError(Exception):
    """
    Base exception class for Hirundo SDK errors
    """

    pass


class InvalidApiResponseError(HirundoError, ValueError):
    """The Hirundo API answered successfully, but without the expected content.

    Subclasses ``ValueError``, which the SDK raised for these responses before.
    """
