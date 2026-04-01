# BPSS Screening Agentic RAG System

An AI-powered agent that analyzes BPSS (Baseline Personnel Security Standard) pre-employment screening data across multiple file formats. Built with LangChain and LangGraph using an agentic RAG architecture.

## Features

- **Multi-format ingestion**: PDFs, DOCX, CSV, XLSX processed automatically
- **Agentic workflow**: LangGraph orchestrates routing, retrieval, grading, structured queries, and answer generation
- **Hybrid retrieval**: Dense (ChromaDB) + sparse (BM25) search with reciprocal rank fusion
- **Parent-child chunking**: Fine-grained retrieval with broader context expansion
- **Structured data querying**: LLM-generated pandas code for tabular analysis
- **Contradiction detection**: Cross-references tracker data, analyst notes, and policy
- **Evidence-backed answers**: Citations to exact files, pages, and sections
- **Missing data identification**: Explicitly flags absent evidence

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Set your OpenAI API key
cp .env.example .env
# Edit .env and add your key

# 3. Run the agent
python main.py
```

## Usage

| Command | Description |
|---------|-------------|
| `python main.py` | Interactive Q&A mode |
| `python main.py --query "question"` | Single query |
| `python main.py --rebuild` | Force rebuild index |
| `python main.py --verbose` | Show agent reasoning steps |

## Dataset Structure

```
dataset/
├── candidate_pack/       # 6 candidate screening packs (DOCX)
│   ├── CAND-101_candidate_pack.docx
│   ├── CAND-102_candidate_pack.docx
│   ├── CAND-103_candidate_pack.docx
│   ├── CAND-104_candidate_pack.docx
│   ├── CAND-105_candidate_pack.docx
│   └── CAND-106_candidate_pack.docx
├── evidence/             # Adjudication and analyst evidence
│   ├── Adjudication_Register.pdf
│   ├── Analyst_Working_Notes.docx
│   └── Email_Approvals_and_Escalations.docx
├── policies/             # BPSS screening policies
│   ├── BPSS_Screening_Policy_v3.pdf
│   └── Screening_Operations_SOP.pdf
├── reference/            # Reference materials
│   └── Permitted_RTW_Evidence_Matrix.pdf
└── structured/           # Tabular tracking data
    ├── bpps_tracker_export.csv
    ├── BPSS_case_tracker.xlsx
    ├── document_inventory.csv
    └── employment_history.csv
```

## Project Structure

```
├── main.py               # Entry point — interactive or single-query mode
├── src/
│   ├── config.py         # Configuration constants
│   ├── loader.py         # Multi-format document loader (recursive)
│   ├── chunker.py        # Parent-child chunking with contextual prefixes
│   ├── retriever.py      # Hybrid retrieval (dense + sparse + RRF)
│   ├── structured_query.py  # LLM-driven pandas query engine
│   ├── prompts.py        # BPSS-specific prompt templates
│   └── graph.py          # LangGraph agent workflow
├── dataset/              # BPSS screening dataset (see above)
├── sample_questions/     # Sample evaluation questions
├── ARCHITECTURE.md       # Architecture note
├── requirements.txt      # Python dependencies
├── .env.example          # API key template
└── .gitignore
```

## How It Works

1. **Routing**: The agent classifies each question as conversational, vectorstore (unstructured), structured (tabular), or hybrid
2. **Retrieval**: Multi-query generation expands the search, hybrid dense+sparse retrieval finds candidates, reciprocal rank fusion merges results
3. **Grading**: Each retrieved chunk is graded for relevance; irrelevant chunks are discarded
4. **Structured Query**: For tabular questions, the LLM generates pandas code executed against the CSV/XLSX data
5. **Generation**: The LLM synthesizes an evidence-backed answer citing exact sources
6. **Quality Check**: Hallucination detection and answer quality assessment with retry on failure

## Sample Questions

See `sample_questions/questions.txt` for the full list. Examples:

- *Which candidate files are not yet ready for BPSS closure, and why?*
- *Compare the adjudication note for CAND-104 with the policy. Is closure justified?*
- *Reconcile any contradictions between the tracker and the analyst notes.*

## Requirements

- Python 3.10+
- OpenAI API key (GPT-4o / GPT-4o-mini)
