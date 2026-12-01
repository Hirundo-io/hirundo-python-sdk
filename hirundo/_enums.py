from enum import Enum, StrEnum


class StringEnum(StrEnum):
    """Use Python's string enum type with the SDK's existing display format."""

    def __str__(self) -> str:
        return Enum.__str__(self)

    def __format__(self, format_spec: str, /) -> str:
        return Enum.__format__(self, format_spec)
