import enum
import os
import warnings
from pathlib import Path
from typing import cast
from urllib.parse import urlparse

from dotenv import find_dotenv, load_dotenv

from hirundo._credentials import (
    load_api_key_from_keyring,
    normalize_api_host,
    with_default_scheme,
)
from hirundo._hirundo_error import HirundoError


class EnvLocation(enum.Enum):
    DOTENV = find_dotenv(".env")
    HOME = Path.home() / ".hirundo.conf"


api_key_from_environment = os.getenv("HIRUNDO_API_KEY")
legacy_api_key_from_environment = os.getenv("API_KEY")

if os.path.exists(EnvLocation.DOTENV.value):
    load_dotenv(EnvLocation.DOTENV.value)
elif os.path.exists(EnvLocation.HOME.value):
    load_dotenv(EnvLocation.HOME.value)


def _get_env_with_deprecation(new_name: str, old_name: str, default: str | None = None):
    new_value = os.getenv(new_name)
    if new_value is not None:
        return new_value

    old_value = os.getenv(old_name)
    if old_value is not None:
        warnings.warn(
            (
                f"Environment variable '{old_name}' is deprecated and will be removed "
                f"in a future release. Use '{new_name}' instead."
            ),
            DeprecationWarning,
            stacklevel=2,
        )
        return old_value

    return default


def _resolve_api_key(
    api_host: str,
    api_key_from_environment: str | None,
    legacy_api_key_from_environment: str | None,
) -> str | None:
    if api_key_from_environment is not None:
        return api_key_from_environment
    if legacy_api_key_from_environment is not None:
        warnings.warn(
            (
                "Environment variable 'API_KEY' is deprecated and will be removed "
                "in a future release. Use 'HIRUNDO_API_KEY' instead."
            ),
            DeprecationWarning,
            stacklevel=2,
        )
        return legacy_api_key_from_environment

    keyring_api_key = load_api_key_from_keyring(api_host)
    if keyring_api_key is not None:
        return keyring_api_key
    return _get_env_with_deprecation("HIRUNDO_API_KEY", "API_KEY")


def _normalize_api_base_url(api_host: str) -> str:
    """Preserve a configured URL prefix while canonicalizing its origin."""
    origin = normalize_api_host(api_host)
    return origin + urlparse(with_default_scheme(api_host)).path.rstrip("/")


# An invalid host must not break `import hirundo` or the CLI commands that fix it,
# so the problem is kept here and raised by `check_api_host` when the host is used.
_api_host_problem: str | None = None
try:
    API_HOST = _normalize_api_base_url(
        cast(
            "str",
            _get_env_with_deprecation(
                "HIRUNDO_API_HOST", "API_HOST", default="https://api.hirundo.io"
            ),
        )
    )
except ValueError as api_host_error:
    API_HOST = ""
    _api_host_problem = str(api_host_error)
API_KEY = _resolve_api_key(
    API_HOST, api_key_from_environment, legacy_api_key_from_environment
)
EXTERNAL_EVAL_ALLOWED_DOWNLOAD_ORIGINS = tuple(
    origin.strip()
    for origin in os.getenv("HIRUNDO_EXTERNAL_EVAL_ALLOWED_DOWNLOAD_ORIGINS", "").split(
        ","
    )
    if origin.strip()
)


class InvalidApiHostError(HirundoError, ValueError):
    """Raised when the configured API host is not a valid HTTP or HTTPS address."""


def check_api_host() -> None:
    """Raise a readable error when the configured API host is invalid.

    Raises:
        InvalidApiHostError: `HIRUNDO_API_HOST` (or the legacy `API_HOST`) is not
            a valid HTTP or HTTPS address.
    """
    if _api_host_problem is not None:
        raise InvalidApiHostError(
            f"The configured Hirundo API host is invalid: {_api_host_problem} "
            "Set HIRUNDO_API_HOST to the address of the Hirundo web interface, "
            "or run `hirundo change-remote`."
        )


class MissingApiKeyError(HirundoError, ValueError):
    """Raised when no Hirundo API key is configured."""


def check_api_key() -> None:
    if not API_KEY:
        raise MissingApiKeyError(
            "Hirundo API key is not configured. Set HIRUNDO_API_KEY or run "
            "`hirundo setup`."
        )
