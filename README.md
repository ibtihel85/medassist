# MedAssist

![CI](https://github.com/ibtihel85/medassist/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

An agentic retrieval-augmented question-answering system over biomedical literature (PubMedQA), built with LangGraph, FAISS and a 4-bit quantised Llama 3.1 8B, plus a multi-layer evaluation suite: retrieval metrics, generation metrics, sentence-level hallucination checks, LLM-as-judge, routing accuracy and confidence calibration.

> **Research project, not a medical device.** Every answer carries a disclaimer, and low-confidence answers are refused.

---

## Problem

Clinicians and researchers ask questions that range from vague ("tell me about those new diabetes drugs") to precise ("SGLT2 inhibitors vs. GLP-1 agonists for cardiovascular outcomes"). A plain RAG pipeline handles both poorly. Vague questions retrieve noise, definition questions don't need retrieval at all, and a confident-sounding answer that isn't grounded in sources is dangerous in a medical context.

MedAssist addresses this with an agent that **routes** each question, **rewrites** vague questions before retrieval, **scores** how well the answer is supported by the retrieved evidence, and **retries or refuses** when support is weak.

---

## Architecture

```
question
   │
   ▼
agent_decide ── LLM returns JSON {tool, needs_rewrite}; heuristic fallback if JSON is invalid
   │
   ├── tool = quick_definition ──► quick_definition (29-term glossary) ──► END
   │                                    └── not in glossary ──► retrieve
   ├── needs_rewrite ──► rewrite_query ──► retrieve
   └── otherwise ───────────────────────► retrieve
                                              │
                         FAISS + MMR (S-PubMedBert-MS-MARCO, k=5, fetch_k=20)
                                              │
                                              ▼
                                       generate_answer  (Llama-3.1-8B-Instruct, 4-bit NF4)
                                              │
                                              ▼
                                         evaluate  ── confidence = mean cosine(answer, sources)
                                              │
                    confidence < 0.40 and retries < 2 ──► rewrite_query (retry)
                                              │
                                              ▼
                     gate: < 0.20 refuse · 0.20–0.40 low-confidence warning · ≥ 0.40 answer
                     + citations + medical disclaimer
```

If the graph raises an exception or returns an empty answer, `MedAssistPipeline` falls back to a direct retrieve-and-generate call, which goes through the same confidence gate.

| Module | Responsibility |
|---|---|
| `src/agents/graph.py`, `nodes.py`, `state.py` | LangGraph `StateGraph`, node factories (LLM and retriever injected through closures), typed state |
| `src/agents/pipeline.py` | Public entry point with error handling and fallback RAG |
| `src/retrieval/` | Biomedical embeddings, FAISS index build and load, MMR retriever |
| `src/generation/` | 4-bit Llama loader, prompts, Pydantic schemas with tolerant JSON parsing |
| `src/utils/confidence.py` | Confidence score, refusal gate, citation formatting |
| `src/data/preprocessing.py` | PubMedQA loading and chunking (512 / 64 overlap) |
| `src/evaluation/` | Evaluation dataset, metrics, hallucination detector, LLM judge, calibration plots |

### Design decisions

- **Route before retrieving.** Definition questions skip the vector store, and vague questions are rewritten first. This saves retrieval and generation calls and improves the context for vague queries.
- **Ground answers, then gate them.** The confidence score drives both the retry loop and the refuse/warn/answer decision. In this domain, refusing is better than a fluent ungrounded answer.
- **MMR retrieval.** PubMedQA abstracts are often near-duplicates. Maximal marginal relevance (`lambda_mult=0.7`) trades a little relevance for more diverse evidence.
- **Domain embeddings.** `S-PubMedBert-MS-MARCO` is trained on biomedical retrieval rather than general web text.

---

## Tech stack

Python · LangGraph · LangChain · Hugging Face Transformers · bitsandbytes (4-bit NF4) · sentence-transformers · FAISS · PubMedQA (Hugging Face Datasets) · RAGAS · ROUGE · BERTScore · scikit-learn · pytest

---

## Getting started

### Requirements

- Python 3.10 or newer
- A CUDA GPU for the 4-bit Llama model (the notebooks were run on Kaggle GPUs)
- A Hugging Face token with access to `meta-llama/Meta-Llama-3.1-8B-Instruct`

### Setup

```bash
git clone https://github.com/ibtihel85/medassist.git
cd medassist
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env          # set HF_TOKEN
```

| Variable | Default | Purpose |
|---|---|---|
| `HF_TOKEN` | – | Access to the gated Llama model |
| `FAISS_INDEX_PATH` | `./faiss_index` | Where the index is written and read |
| `LOG_LEVEL` | `INFO` | Logging verbosity |

Model names, retrieval parameters and confidence thresholds are in `src/config/settings.py`.

### Build the index (one-off)

```bash
python scripts/build_index.py     # PubMedQA pqa_artificial (~211k records) → chunks → FAISS
```

### Ask questions

```bash
python main.py --question "What is the role of immunotherapy in non-small cell lung cancer?"
python main.py                    # interactive REPL
python main.py -q "Define p-value" --quiet
```

### Run the evaluation

```bash
python evaluate.py                       # full suite, writes CSVs, plots and a report
python evaluate.py --skip-judge          # skip LLM-as-judge (faster, less GPU memory)
```

---

## Evaluation

The evaluation set (`src/evaluation/dataset.py`) has **14 hand-written questions** across six groups: literature search (4), vague queries that need rewriting (2), definitions (2), safety-sensitive (2), out-of-distribution (2) and adversarial false-premise (2). Each has a reference answer, key concepts and the expected route.

Results from the run in [`notebooks/med-assist-evaluation.ipynb`](notebooks/med-assist-evaluation.ipynb) (single run, GPU notebook):

| Area | Metric | Result |
|---|---|---|
| Routing | Correct tool chosen | 88.9% |
| Retrieval | Mean query–chunk cosine relevance | 0.923 |
| Retrieval | Best reference–chunk similarity ("recall" proxy) | 0.909 |
| Generation | Answer–context cosine ("faithfulness" proxy) | 0.950 |
| Generation | BERTScore F1 vs. reference | 0.510 |
| Generation | ROUGE-L vs. reference | 0.081 |
| LLM-as-judge (7 cases) | Pass rate | 1 / 7 (14.3%) |
| Calibration | Expected Calibration Error | 0.395 (poor) |
| Calibration | Pearson r (confidence vs. judged quality) | 0.70 (p = 0.005) |

**How to read these numbers:**

- The retrieval and faithfulness metrics are **embedding-similarity proxies**, not labelled relevance judgements. They show that retrieved text is on-topic, but they can't tell whether it is the right evidence. That is why precision and MRR saturate at 1.0 and aren't reported above.
- The **LLM judge is much stricter**. Only 1 of 7 answers passed, with completeness and groundedness scoring lowest. This is the most realistic signal in the table.
- **Confidence is a useful ranking signal** (r = 0.70) **but badly calibrated** (ECE 0.395). The thresholds work as a gate, but the raw score shouldn't be read as a probability.
- The sentence-level hallucination detector reported 0% unsupported sentences, but most answers produced fewer than one parsable sentence, so this result is not meaningful yet.

---

## Testing

```bash
pytest tests/ -q
```

14 unit tests cover JSON parsing of LLM output (including markdown fences and invalid JSON), the glossary, confidence scoring edge cases and citation formatting. The LLM is not needed. One test downloads the embedding model from Hugging Face.

---

## Project structure

```
main.py                 CLI: single question or REPL
evaluate.py             CLI: full evaluation suite
scripts/build_index.py  build the FAISS index from PubMedQA
src/
  agents/               LangGraph graph, nodes, state, pipeline
  retrieval/            embeddings, FAISS store
  generation/           LLM loader, prompts, schemas
  evaluation/           dataset, metrics, hallucination, judge, plots
  data/                 PubMedQA loading and chunking
  utils/                confidence gate, constants, logging
  config/               settings
notebooks/              exploration, agent walkthrough, evaluation run
tests/                  unit tests
```

---

## Limitations and next steps

- **Small evaluation set.** 14 questions are enough to find failure modes but too few for reliable averages. Next step: a few hundred `pqa_labeled` questions with gold PubMed IDs, so retrieval can be scored against labels.
- **Proxy metrics.** Replace the cosine "faithfulness" with an NLI or claim-level metric, and calibrate the confidence score (for example with isotonic regression on judged outcomes).
- **Answer completeness.** The judge's lowest scores were completeness and groundedness. Larger context windows or a re-ranking step are the obvious levers to try.
- **GPU required for generation.** No served API yet. A FastAPI wrapper and an option to use a hosted or Ollama model would make it easier to run.

---

## License

MIT, see [LICENSE](LICENSE).
