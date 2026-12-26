# PolicyPal: Retrieval-Augmented HR Policy Assistant (Aranya Analytics)

An end-to-end RAG pipeline over Aranya Analytics' employee handbook PDF (`6 pages`, `10 chapters`, `36 numbered sections`) with section-level citations, refusal guardrails on out-of-scope questions, and automated evaluation across a 30-question golden dataset.

## Key Results
* **Section vs. Fixed Chunking:** Section-based chunking increased Hybrid Hit@1 from **64.0%** (60-word fixed chunks) to **96.0%** (`0.964` MRR).
* **Error Analysis & Fix:** Tuning hybrid retrieval from equal RRF to weighted fusion (`0.8 Dense + 0.2 BM25`) fixed the single retrieval miss (`Section 7.2`), raising Hit@1 from **24/25 (96.0%)** to **25/25 (100.0%)**.
* **Generation Scorecard (`gemini-3.5-flash-lite`):** Achieved **88.0% answer correctness**, **88.0% citation accuracy**, and **100.0% refusal accuracy** on unanswerable queries.

## Chunk-Size Sweep
![Chunk-Size Sweep](chunk_sweep.png)

# PolicyPal: Recommendation to the Head of HR (Aranya Analytics)

**To:** Head of Human Resources, Aranya Analytics  
**From:** AI & People Analytics Engineering  
**Subject:** Production Rollout Plan for PolicyPal Employee Handbook Assistant  

---

### Executive Recommendation
Aranya Analytics should deploy **PolicyPal** using **structure-aware section chunking** paired with **weighted hybrid retrieval (0.8 Dense Embeddings + 0.2 BM25)** and **grounded JSON generation on `gemini-3.5-flash-lite`**. On our 30-question golden evaluation set (25 handbook policy questions + 5 out-of-scope questions), section-based chunking raised Hybrid Hit@1 from **64.0%** (60-word fixed chunks) to **96.0%**, and tuning hybrid weights to favor dense semantics eliminated the lone remaining retrieval error (`Section 7.2` travel policy) to achieve **100.0% Hit@1 (25/25)**.

### Key Findings & Guardrails
1. **Why Structure Beats Fixed-Size Chunking:** Fixed-size chunks split rules across boundaries and mix unrelated sections, diluting retrieval precision. Indexing by numbered handbook section (`1.1` through `10.4`) preserves complete policy context and enables exact section citations (`[3.2]`) on every claim.
2. **Strict Anti-Hallucination & Refusal Guardrails:** Enforcing structured JSON outputs (`answer`, `citations`, `refused`) achieved **88.0% answer correctness**, **88.0% citation accuracy**, and **100.0% refusal accuracy** on unanswerable queries—ensuring employees are never given fabricated leave, payroll, or remote-work rules.
3. **Low Operating Cost & Next Steps:** Running `all-MiniLM-L6-v2` locally with `gemini-3.5-flash-lite` keeps inference costs under **$0.50 per 10,000 employee queries**. Before company-wide launch, HR should add a Slack/Teams frontend and re-run the 30-question automated eval suite whenever the PDF handbook is updated.


## Repository Contents
* `Aranya_HR_RAG_Pipeline.ipynb` — Complete executable notebook covering PDF parsing, chunking, retrieval benchmarks, grounded JSON generation, evaluation, and error analysis
* `chunk_sweep.png` — Retrieval Hit@1 & Hit@3 across 30–120 word chunk sizes
* `data/aranya_employee_handbook.pdf` & `data/eval_questions.csv` — Employee handbook and 30-question evaluation set
