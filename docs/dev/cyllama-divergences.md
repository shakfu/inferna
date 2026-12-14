# Deliberate divergences from cyllama

inferna ports cyllama's binding fixes. These differences are intentional. Port anything not listed here.

| Area | cyllama | inferna | Reason |
|-|-|-|-|
| `LlamaModel.close()` | frees the model; closes its contexts first and refuses during an in-flight native call | absent; the model is freed when its last reference drops | Contexts, vocabularies, mtmd contexts and LoRA adapters hold a strong reference to the model (`model_obj`, or `parent` in `LlamaVocabW`), so it cannot be freed under them. An early `close()` would need a null check in every `LlamaModel` method and in each dependent, and tracking of in-flight calls under free-threading. `del model` frees it at once in CPython when nothing else holds it. |
| `memory.py` argument names | `ctx_size`, `batch_size` | `n_ctx`, `n_batch` | Renaming breaks callers in a patch release. inferna's names match `LlamaContextParams.n_ctx` and `n_batch`. The estimator formulas are the same. |
| `LlamaModelParams.kv_overrides` | dict only | dict; the list of `LlamaModelKvOverride` still works with a `DeprecationWarning` until 2.0 | inferna 1.0.0 accepted the list, so removing it is a major-version change. |
| Agent, RAG, integration and server layers | present | removed in 1.0.0 | inferna is the binding layer only; those stay in cyllama. |
