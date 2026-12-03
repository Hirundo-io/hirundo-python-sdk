import json

from hirundo.dataset_enum import StorageTypes


def test_storage_enum_displays_and_serializes_its_value() -> None:
    assert str(StorageTypes.S3) == "S3"
    assert f"{StorageTypes.S3:>4}" == "  S3"
    assert json.dumps(StorageTypes.S3) == '"S3"'
    assert StorageTypes("S3") is StorageTypes.S3
