import json

from hirundo.dataset_enum import StorageTypes


def test_storage_enum_preserves_display_and_wire_formats() -> None:
    assert str(StorageTypes.S3) == "StorageTypes.S3"
    assert f"{StorageTypes.S3:>20}" == "     StorageTypes.S3"
    assert json.dumps(StorageTypes.S3) == '"S3"'
    assert StorageTypes("S3") is StorageTypes.S3
