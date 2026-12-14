.. meta::
   :http-equiv=Content-Security-Policy: default-src 'self'; frame-ancestors 'none'

hirundo.unlearning_llm module
=============================

Client-side model paths
-----------------------

``LocalTransformersModel.local_path`` records the path used by the Hirundo server.
If the SDK client runs on a different filesystem, pass the equivalent client path
when loading an unlearning adapter:

.. code-block:: python

   pipeline = llm.get_hf_pipeline_for_run(
       run_id,
       base_model_path="/path/on/sdk-client/Qwen3-0.6B",
   )

Transformers loads the tokenizer, configuration, and base model from this path.
The SDK still loads the PEFT adapter from the downloaded run archive.

Per-role token limits
---------------------

Pass a single integer to set the same limit for all datasets, or set each role
separately:

.. code-block:: python

   from hirundo.unlearning_llm import DatasetType, UnlearningLlmAdvancedOptions

   options = UnlearningLlmAdvancedOptions(
       max_tokens_for_model={
           DatasetType.FORGET: 512,
           DatasetType.RETAIN: 1024,
           DatasetType.UTILITY: 2048,
       },
   )

.. note::

   The ``max_tokens_for_model`` field name is unchanged. For per-role limits,
   replace ``DatasetType.BIAS`` with ``DatasetType.FORGET``,
   ``DatasetType.UNBIAS`` with ``DatasetType.RETAIN``, and ``DatasetType.NORMAL``
   with ``DatasetType.UTILITY``. The corresponding API keys change from
   ``bias`` to ``forget``, ``unbias`` to ``retain``, and ``normal`` to ``utility``.

   Upgrade Platform and the SDK together when using per-role limits. An older
   SDK can fail to list runs that contain migrated per-role limits. Scalar and
   unset limits are unchanged.

.. automodule:: hirundo.unlearning_llm
   :members:
   :undoc-members:
   :show-inheritance:
