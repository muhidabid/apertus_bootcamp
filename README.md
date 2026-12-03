# Apertus mini lab

A small, provider-configurable grounded Q&A pipeline for Hack Apertus Basel.
It uses fictional policy documents, no private data, and Python's standard library.

## Run offline first

Python 3.10+:

```sh
python mini_lab.py --mock
python mini_lab.py --mock --eval
```

Mock mode is a deterministic fixture, NOT an Apertus model or a model quality benchmark.

## Use the real model

Create a key at https://platform.publicai.co/docs. Check your account limits and model availability.
Set an environment variable in your terminal (never commit your key):

macOS/Linux:
```sh
export PUBLICAI_API_KEY='YOUR_KEY'
python mini_lab.py
python mini_lab.py --eval
```

Windows PowerShell:
```powershell
$env:PUBLICAI_API_KEY = 'YOUR_KEY'
python mini_lab.py
python mini_lab.py --eval
```

The default model ID and endpoint follow the Public AI developer docs on 2 December 2026.
You can override APERTUS_BASE_URL and APERTUS_MODEL for an OpenAI-compatible provider.
For a real local endpoint, set those variables and use the exact installed model name.
The live API is not tested here; you need your own credentials and network access.

## Understand the pipeline

Question -> lexical retrieval -> source-grounded prompt -> Apertus -> JSON parsing -> deterministic validation -> answer with source IDs or abstention.

1. Run a known question: `python mini_lab.py "When must travel expenses be submitted?"`
2. Run an unknown question: `python mini_lab.py "What is the annual gym membership allowance?"`
3. Compare with retrieval disabled: `python mini_lab.py --baseline "When must travel expenses be submitted?"`
4. Add five new documents and tests. Try paraphrases, German queries, and misleading text in documents.
5. Replace lexical retrieval with multilingual embeddings if needed; compare retrieval and answer accuracy.
6. If the endpoint supports JSON-schema constrained decoding, use it and retain validation.

The validator checks schema and whether source IDs exist, not whether a claim is actually entailed by the cited text. The four tests are educational, not a statistically meaningful evaluation. The mock fixture simply returns a retrieved passage. The baseline intentionally supplies no evidence with the same grounded instructions, so its expected response is abstention. For a meaningful comparison, add full-context and plain-LLM baselines and a larger held-out set.

Sources: https://platform.publicai.co/docs ; https://huggingface.co/swiss-ai/Apertus-v1.5-8B ; https://github.com/aai-institute/apertus-n8n
