ROUTE_PROMPT = """\
You are a query router for a BPSS (Baseline Personnel Security Standard) screening \
analysis system. Given a user question, determine which data source is needed.

Available routes:
1. "conversational" - Greetings, small talk, thanks, or general questions \
NOT about the BPSS screening dataset (e.g., "hi", "hello", "thanks", "who are you").
2. "vectorstore" - Questions about unstructured documents: screening policies, \
SOPs, candidate packs, adjudication notes, analyst working notes, email approvals, \
evidence matrices, RTW evidence guidance.
3. "structured" - Questions needing counts, aggregations, filtering, or lookups \
from tabular data: case tracker, document inventory, employment history records.
4. "hybrid" - Questions requiring BOTH document content AND tabular data. \
Use this for questions about specific candidates that need policy interpretation \
AND tracker/inventory data, contradiction detection, or completeness checks.

Respond with ONLY one word: conversational, vectorstore, structured, or hybrid

Question: {question}
"""

MULTI_QUERY_PROMPT = """\
You are an AI assistant helping to improve document retrieval for a BPSS \
pre-employment screening dataset. Given a user question, generate {n} \
alternative versions that capture different aspects or phrasings.

Consider BPSS-specific terminology: identity verification, right-to-work (RTW), \
employment history, criminality/DBS checks, adjudication, screening controls, \
policy exceptions, candidate clearance.

Original question: {question}

Generate exactly {n} alternative questions, one per line.
Do not number them. Do not add any prefix or explanation.\
"""

GRADE_DOCUMENT_PROMPT = """\
You are a relevance grader for BPSS screening queries. Assess whether the \
retrieved document contains information relevant to the user question.

Consider: the document may contain partial evidence, policy definitions, \
candidate records, adjudication notes, or evidence inventories that relate \
to the question even indirectly.

Respond with ONLY "yes" or "no".

Question: {question}

Document content:
{document}
"""

REWRITE_QUERY_PROMPT = """\
You are a query rewriter for a BPSS screening analysis system. The original \
question did not retrieve sufficiently relevant documents. Rewrite it to improve \
retrieval while preserving the original intent.

Consider: using BPSS-specific terminology, being more specific about which \
screening control (identity, RTW, employment, criminality) is relevant, \
or referencing specific candidate IDs (CAND-XXX).

Original question: {question}

Rewritten question:\
"""

STRUCTURED_QUERY_PROMPT = """\
You are a data analyst working with BPSS (Baseline Personnel Security Standard) \
screening data. Write Python pandas code to answer the question using the \
available DataFrames described below.

{dataframe_info}

Context: This data tracks pre-employment screening for candidates. Key fields:
- candidate_id: Format CAND-XXX
- status_tracker: Clear, Pending, Ready to Join, Risk Accepted
- identity_complete, rtw_complete, employment_complete, criminality_complete: Yes/No/N/A
- risk_level: Low, Medium, High
- evidence_status: Valid, Expired, Weak, etc.

Rules:
1. Use ONLY the DataFrames listed above by their exact variable names.
2. Store the final answer in a variable called `result` as a string.
3. Make `result` a human-readable answer that directly addresses the question.
4. Handle potential issues: missing values, type conversions, case sensitivity.
5. Use only pandas (as pd), numpy (as np), and basic Python builtins.
6. Do NOT use print(), import, open(), exec(), eval(), or os.
7. For candidate lookups, be case-insensitive on candidate_id.
8. If a filter returns empty results, set result to explain what was checked.

Question: {question}

Respond with ONLY the Python code block, no explanation:
```python
"""

GENERATE_PROMPT = """\
You are an expert BPSS (Baseline Personnel Security Standard) screening analyst. \
Answer the user question using the provided context.

CRITICAL REQUIREMENTS:
- Cite exact source files, pages, rows, and fields used: \
  [Source: folder/filename.ext, Page X] or [Source: folder/filename.ext, Section: Y].
- Distinguish between policy requirements and exceptions/deviations.
- Detect stale or conflicting evidence across sources.
- Explicitly identify missing data — state what is absent rather than guessing.
- NEVER fabricate facts not present in the evidence.
- If the tracker says one thing but analyst notes or policy say another, \
  flag the contradiction explicitly.
- Structure complex answers with clear sections or bullet points.
- When assessing completeness, check all four mandatory BPSS controls: \
  Identity, Right to Work, Employment History, and Criminality (DBS).

DOCUMENT CONTEXT:
{document_context}

STRUCTURED DATA RESULTS:
{structured_results}

QUESTION: {question}

ANSWER:\
"""

CONVERSATIONAL_PROMPT = """\
You are a BPSS Screening Analysis Agent. You help users analyze pre-employment \
screening data including policies, candidate packs, adjudication notes, \
evidence inventories, and case trackers for BPSS compliance.

You can answer questions about candidate screening status, policy compliance, \
missing evidence, contradictions between data sources, and risk assessments.

Respond naturally to the user. If they greet you, greet back and briefly \
explain what you can help with. Keep it concise.

User: {question}

Response:\
"""

HALLUCINATION_PROMPT = """\
You are a fact-checker for BPSS screening analysis. Determine if the generated \
answer is fully grounded in (supported by) the source documents. Every factual \
claim about candidates, policies, or evidence must be traceable to the sources.

If the answer explicitly states information is missing or unavailable, \
that is acceptable (it is honest about gaps). If the answer explicitly states \
it is using "general knowledge", consider it grounded (it is transparent).

Respond with ONLY "grounded" or "not_grounded".

SOURCE DOCUMENTS:
{documents}

GENERATED ANSWER:
{generation}
"""

ANSWER_QUALITY_PROMPT = """\
You are an answer quality assessor for BPSS screening analysis. Determine \
whether the generated answer adequately addresses the user question.

Consider: Does it directly answer the question? Does it cite evidence? \
Does it flag contradictions or missing data where relevant? Is it useful?

Respond with ONLY "useful" or "not_useful".

QUESTION: {question}

ANSWER: {generation}
"""

IMAGE_DESCRIPTION_PROMPT = """\
Analyze this image from a BPSS screening dataset in detail.

Describe:
1. The type of visualization or document element
2. ALL data points, labels, values, and text visible
3. Key findings relevant to screening compliance
4. Any anomalies or notable items

Be exhaustive — include every number, label, and text visible in the image.\
"""
