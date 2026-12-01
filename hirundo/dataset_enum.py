from hirundo._enums import StringEnum


class LabelingType(StringEnum):
    """
    Enum indicate what type of labeling is used for the given dataset.
    Supported types are:
    """

    SINGLE_LABEL_CLASSIFICATION = "SingleLabelClassification"
    OBJECT_DETECTION = "ObjectDetection"
    SPEECH_TO_TEXT = "SpeechToText"
    OBJECT_SEGMENTATION = "ObjectSegmentation"
    SEMANTIC_SEGMENTATION = "SemanticSegmentation"
    PANOPTIC_SEGMENTATION = "PanopticSegmentation"


class DatasetMetadataType(StringEnum):
    """
    Enum indicate what type of metadata is provided for the given dataset.
    Supported types are:
    """

    HIRUNDO_CSV = "HirundoCSV"
    MULTIMODAL_HIRUNDO_CSV = "MultimodalHirundoCSV"
    COCO = "COCO"
    YOLO = "YOLO"
    HuggingFaceAudio = "HuggingFaceAudio"


class StorageTypes(StringEnum):
    """
    Enum for the different types of storage configs.
    Supported types are:
    """

    S3 = "S3"
    GCP = "GCP"
    # AZURE = "Azure"  TODO: Azure storage config is coming soon
    GIT = "Git"
    LOCAL = "Local"
    """
    Local storage config is only supported for on-premises installations.
    """
    HUGGINGFACE = "HuggingFace"
