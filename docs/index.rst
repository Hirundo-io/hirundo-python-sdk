.. hirundo documentation master file, created by
   sphinx-quickstart on Sun Jul 21 10:18:47 2024.
   You can adapt this file completely to your liking, but it should at least
   contain the root `toctree` directive.

.. meta::
   :http-equiv=Content-Security-Policy: default-src 'self'; frame-ancestors 'none'

Hirundo Python SDK
==================

Welcome to the ``hirundo`` client library documentation. This SDK connects to the
Hirundo platform and provides APIs for:

- LLM behavior unlearning runs (reducing bias, prompt injections and other unwanted behaviors).
- LLM behavior eval runs (measuring bias and hallucination).
- Dataset QA for machine learning datasets.

Getting started
---------------

Install the SDK:

.. code-block:: bash

   pip install hirundo

Configure API access:

.. code-block:: bash

   hirundo setup

The CLI stores the API key in the operating system's credential store and keeps
the API host in ``.env`` or ``~/.hirundo.conf``. If no usable credential store
is available, the default ``auto`` mode warns and writes the key to the selected
configuration file with owner-only permissions.

For CI, containers, SSH sessions, and headless servers, set
``HIRUNDO_API_KEY`` through the environment or a secret manager instead of
persisting it locally. Environment variables take precedence over the keyring
and configuration files. Use ``--key-storage keyring`` to require a keyring or
``--key-storage file`` to choose the private-file fallback explicitly. Native
macOS, Windows, Secret Service, KWallet, and libsecret stores are accepted;
plaintext and unknown backends are rejected. Selecting file storage removes an
older keyring entry for the same API host to prevent stale credentials from
taking precedence. If the keyring is locked or refuses to remove that entry,
the CLI does not save the new key; unlock the keyring and try again. On
Windows, the private file's access-control list grants only your user. If the
file's permissions cannot be set, for example on a drive that has none, the CLI
leaves the file unchanged when it would contain the API key, and otherwise
saves it with a warning.

LLM behavior unlearning
-----------------------

The SDK can launch unlearning runs to reduce unwanted behaviors in LLMs. A run
targets one or more behaviors (bias, prompt injection, or custom datasets)
and returns an adapter that can be used with Hugging Face Transformers pipelines.

Example:

.. literalinclude:: llm_unlearning_example.py
   :language: python

LLM behavior eval
-----------------

The server runs Inspect against a registered model or a completed unlearning
run. Choose ``BBQ_BIAS``, ``BBQ_UNBIAS``, ``UNQOVER_BIAS``, ``HALU_EVAL`` or
``MED_HALLU``. Only BBQ and UNQOVER accept a bias type. Omitting it selects
``ALL``. The SDK does not install an evaluation runtime.

For example, launch a run with
``hirundo eval run --model-id 123 --preset BBQ_BIAS --bias-type GENDER``
or use Python as shown below.

.. literalinclude:: llm_behavior_eval_example.py
   :language: python

The result's ``cached_zip_path`` points to the original download, including
native Inspect logs in ``responses/logs/``. With pandas or polars installed,
``summary_brief`` contains the rows of ``responses/summary_brief.csv``.
Use the reported metric, score and runtime for each benchmark. Inspect scores
start a new baseline and cannot be compared directly with historical reductions.

The run record's ``result_format`` identifies the archive as ``inspect`` or
``legacy``. Older servers may omit it, in which case the SDK checks the ZIP
layout. Historical runs retain their preset names and metrics in list and
detail responses. Open older model-folder archives directly. The SDK no longer
parses those summaries or provides a full CSV. The injection, XSTest,
OR-Bench and CCPC-500 presets cannot be launched. Check the external catalogue
for separately available tasks. OR-Bench Hard-1K is only a subset, and
CCPC-500 has no replacement.

External evaluations
--------------------

Run server-owned Inspect evaluations. The deployment catalogue determines which
tasks are available, so applications should retrieve it before launching a run.

.. literalinclude:: external_eval_example.py
   :language: python

Dataset QA
----------

You can run QA on datasets without sharing your training code. The API supports
multiple labeling types, including:

- Single-label classification
- Object detection
- Object/semantic/panoptic segmentation
- Speech-to-text
- Tabular classification
- Timeseries classification

Supported storage backends include:

- Amazon S3
- Google Cloud Storage (GCS)
- Git repositories with LFS (GitHub, Hugging Face)
- Local storage for on-premises installations

For on-premises local storage, pass ``StorageTypes.LOCAL`` on the dataset. The
SDK resolves the organization's existing local storage config when creating the
dataset, so examples do not need hard-coded storage config IDs:

.. code-block:: python

   QADataset(
       name="on-prem local dataset",
       labeling_type=LabelingType.SINGLE_LABEL_CLASSIFICATION,
       storage_config=StorageTypes.LOCAL,
       labeling_info=HirundoCSV(
           csv_url=Url("file:///datasets/my-dataset/metadata.csv"),
       ),
       modality=ModalityType.TABULAR,
   )

Classification example:

.. literalinclude:: dataset_qa_classification_example.py
   :language: python

Object detection example:

.. literalinclude:: dataset_qa_object_detection_example.py
   :language: python

Timeseries example:

.. literalinclude:: dataset_qa_timeseries_example.py
   :language: python

Multimodal example:

.. literalinclude:: dataset_qa_multimodal_example.py
   :language: python

API reference
-------------

.. toctree::
   :maxdepth: 2

   modules

Google Colab notebooks
----------------------

You can find more examples in the
`Google Colab notebooks <https://github.com/Hirundo-io/hirundo-python-sdk/tree/main/notebooks>`_.
