# Architecture Note

## Overview

This system implements an **Agentic RAG** (Retrieval-Augmented Generation) pipeline for analyzing BPSS pre-employment screening data. It processes mixed-format documents (PDFs, DOCX, CSV, XLSX) and uses a LangGraph-orchestrated agent to route questions, retrieve evidence, query structured data, and produce grounded answers with citations.

## System Architecture

```
User Question
      │
      ▼
┌─────────────┐
│   Router     │ ← Classifies: conversational / vectorstore / structured / hybrid
└──────┬───┬──┘
       │   │
       │   └──────────────────────┐
       ▼                          ▼
┌──────────────┐          ┌──────────────────┐
│  Retriever   │          │ Structured Query │
│  (Hybrid)    │          │ Engine (Pandas)  │
└──────┬───────┘          └───────┬──────────┘
       │                          │
       ▼                          │
┌──────────────┐                  │
│  Document    │                  │
│  Grader      │                  │
└──────┬───────┘                  │
       │         ┌────────────────┘
       ▼         ▼
┌─────────────────────┐
│  Answer Generator   │ ← Synthesizes from documents + structured results
└──────────┬──────────┘
           ▼
┌─────────────────────┐
│  Quality Checker    │ ← Hallucination + usefulness grading
└──────────┬──────────┘
           ▼
      Final Answer
```

## Key Design Decisions

### 1. Agentic RAG over Simple RAG

A simple RAG pipeline retrieves-then-generates in one pass. This system uses LangGraph to build a **stateful agent** with conditional routing, retry logic, and quality gates. This handles the BPSS dataset's complexity: questions may need policy documents, tabular tracker data, or both.

The agent graph supports:
- **Adaptive routing** — different data sources for different question types
- **Self-correction** — query rewriting when initial retrieval is poor
- **Quality gates** — hallucination detection before returning answers

### 2. Hybrid Retrieval (Dense + Sparse + RRF)

Neither pure semantic search nor keyword search alone is sufficient for BPSS data. Policy documents contain specific terminology (e.g., "Section 4.2", "DBS check") best matched by keywords, while conceptual questions (e.g., "is closure justified?") need semantic understanding.

The retrieval pipeline:
1. **Multi-query generation** — LLM generates alternative phrasings to improve recall
2. **Dense search** — ChromaDB with OpenAI embeddings (`text-embedding-3-small`)
3. **Sparse search** — BM25 for exact keyword matching
4. **Reciprocal Rank Fusion** — merges and re-ranks results from all queries and methods
5. **Parent expansion** — replaces matched child chunks with their parent chunks for richer context

### 3. Parent-Child Chunking

Small child chunks (~500 tokens) are indexed for precise retrieval. When a child matches, its parent chunk (~1500 tokens) is returned to the LLM, providing surrounding context critical for understanding policy clauses and screening notes in full.

### 4. Structured Data Handling

Tabular data (CSV/XLSX) is loaded into pandas DataFrames. The LLM generates and executes pandas code in a sandboxed environment. This allows complex queries: filtering by candidate, cross-referencing completion flags, identifying gaps in employment history, etc.

### 5. Contradiction and Gap Detection

The BPSS dataset intentionally embeds contradictions (e.g., tracker marks CAND-104 as "Clear" while evidence is incomplete). The generation prompt explicitly instructs the LLM to:
- Cross-reference tracker status against actual evidence
- Flag discrepancies between data sources
- Identify missing information rather than inventing facts

## Technology Stack

| Component | Technology |
|-----------|-----------|
| Orchestration | LangGraph (stateful agent graph) |
| LLM | GPT-4o (generation), GPT-4o-mini (routing, grading) |
| Embeddings | OpenAI text-embedding-3-small |
| Vector store | ChromaDB (persistent) |
| Sparse search | BM25 (rank-bm25) |
| Document parsing | PyMuPDF (PDF), python-docx (DOCX), pandas (CSV/XLSX) |
| Framework | LangChain |

## Performance Considerations

- **Index caching**: ChromaDB, BM25 index, and DataFrames are persisted to disk. Subsequent runs load from cache in ~7-8 seconds instead of rebuilding (~30s+).
- **Two-tier LLM usage**: GPT-4o-mini handles routing, grading, and query rewriting (fast, cheap). GPT-4o handles answer generation (high quality).
- **Recursive file discovery**: The loader scans subdirectories automatically, so the dataset's folder structure is preserved without flattening.
