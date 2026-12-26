# ========================================
# CELL 1
# ========================================
%pip install pypdf

# ========================================
# CELL 2
# ========================================
import re
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

# ==========================================
# STEPS 01 TO 02: READ PDF & SPLIT BY SECTION (TEACHER'S EXACT CODE)
# ==========================================
pages = [
    p.extract_text() for p in PdfReader(r"C:\Users\abirseng\Videos\Python\PolicyPal_Week3_Project\Data\aranya_employee_handbook.pdf").pages
]
# Drop repeated header/footer lines, keep page numbers as metadata
clean = [
    "\n".join(
        l
        for l in pg.splitlines()
        if not l.startswith(("Aranya Analytics Pvt Ltd", "Confidential"))
    )
    for pg in pages
]

SECTION = re.compile(r"^(\d+\.\d+)\s+(.+)$", re.M)

section_chunks = []
for page_num, pg_text in enumerate(clean, start=1):
  matches = list(SECTION.finditer(pg_text))
  for idx, m in enumerate(matches):
    sec_id = m.group(1).strip()
    sec_title = m.group(2).strip()
    start = m.end()
    end = matches[idx + 1].start() if idx + 1 < len(matches) else len(pg_text)
    body = " ".join(pg_text[start:end].split())
    section_chunks.append({
        "chunk_id": f"sec_{sec_id}",
        "section": sec_id,
        "title": sec_title,
        "page": page_num,
        "text": body,
        "full_text": f"[{sec_id}] {sec_title}: {body}",
    })

df_sec = pd.DataFrame(section_chunks)
print(
    f"Parsed {len(pages)} pages into {len(df_sec)} numbered section chunks."
)

# ==========================================
# STEP 03: FIXED-SIZE CHUNKING (60 WORDS DEFAULT + SWEEP 30 TO 120 WORDS)
# ==========================================
def build_fixed_chunks(word_limit=60, overlap=10):
  chunks = []
  # Map each section's text with its true section ID so we can score hit@k accurately
  for _, row in df_sec.iterrows():
    words = row["full_text"].split()
    step = max(1, word_limit - overlap)
    for i in range(0, len(words), step):
      piece = " ".join(words[i : i + word_limit])
      if piece.strip():
        chunks.append({
            "chunk_id": f"fix_{row['section']}_{i}",
            "section": row["section"],
            "title": row["title"],
            "page": row["page"],
            "text": piece,
            "full_text": piece,
        })
  return pd.DataFrame(chunks)

df_fix60 = build_fixed_chunks(word_limit=60, overlap=10)
print(f"Built {len(df_fix60)} fixed-size chunks (60 words).")

# Load 30 evaluation questions
eval_q = pd.read_csv("data/eval_questions.csv")
# Ensure boolean answerable column
eval_q["answerable"] = eval_q["answerable"].astype(str).str.lower().isin(["true", "1", "yes"])
ans_q = eval_q[eval_q["answerable"]].reset_index(drop=True)
print(
    f"Loaded {len(eval_q)} evaluation questions ({len(ans_q)} answerable,"
    f" {len(eval_q) - len(ans_q)} unanswerable)."
)

# ==========================================
# STEP 04 & 05: BM25, DENSE & HYBRID RETRIEVAL EVALUATION
# ==========================================
embed_model = SentenceTransformer("all-MiniLM-L6-v2")

def compute_bm25_matrix(docs, query_list, k1=1.5, b=0.75):
  tok_docs = [d.lower().split() for d in docs]
  N = len(tok_docs)
  avgdl = np.mean([len(d) for d in tok_docs])
  df_counts = {}
  for d in tok_docs:
    for w in set(d):
      df_counts[w] = df_counts.get(w, 0) + 1
  idf = {w: np.log((N - c + 0.5) / (c + 0.5) + 1) for w, c in df_counts.items()}

  scores = np.zeros((len(query_list), N))
  for qi, q in enumerate(query_list):
    q_words = q.lower().split()
    for di, doc in enumerate(tok_docs):
      dl = len(doc)
      s = 0.0
      for w in q_words:
        if w in idf:
          tf = doc.count(w)
          s += (
              idf[w]
              * (tf * (k1 + 1))
              / (tf + k1 * (1 - b + b * (dl / avgdl)))
          )
      scores[qi, di] = s
  return scores

def rrf_fuse(s_bm25, s_dense, k=60):
  r1 = np.argsort(np.argsort(-s_bm25, axis=1), axis=1)
  r2 = np.argsort(np.argsort(-s_dense, axis=1), axis=1)
  return 1.0 / (k + r1 + 1) + 1.0 / (k + r2 + 1)

def eval_retrieval(chunks_df, q_df):
  docs = chunks_df["full_text"].tolist()
  secs = chunks_df["section"].tolist()
  q_list = q_df["question"].tolist()

  s_bm25 = compute_bm25_matrix(docs, q_list)
  d_emb = embed_model.encode(
      docs, normalize_embeddings=True, show_progress_bar=False
  )
  q_emb = embed_model.encode(
      q_list, normalize_embeddings=True, show_progress_bar=False
  )
  s_dense = q_emb @ d_emb.T
  s_hybrid = rrf_fuse(s_bm25, s_dense)

  out = {}
  for method_name, mat in [
      ("BM25", s_bm25),
      ("Dense", s_dense),
      ("Hybrid", s_hybrid),
  ]:
    h1, h3, mrr = [], [], []
    for qi, true_sec in enumerate(q_df["source_section"].astype(str)):
      ranked_idx = np.argsort(-mat[qi])
      ranked_secs = [secs[i] for i in ranked_idx]
      # Deduplicate section order while preserving first rank
      seen = []
      for s in ranked_secs:
        if s not in seen:
          seen.append(s)
      h1.append(1 if true_sec == seen[0] else 0)
      h3.append(1 if true_sec in seen[:3] else 0)
      mrr.append(1.0 / (seen.index(true_sec) + 1) if true_sec in seen else 0.0)
    out[method_name] = {
        "Hit@1 (%)": round(np.mean(h1) * 100, 1),
        "Hit@3 (%)": round(np.mean(h3) * 100, 1),
        "MRR": round(np.mean(mrr), 3),
    }
  return out, s_hybrid, d_emb

res_fix, _, _ = eval_retrieval(df_fix60, ans_q)
res_sec, sec_hybrid_scores, sec_d_emb = eval_retrieval(df_sec, ans_q)

comp_rows = []
for strat, res_dict in [
    ("Fixed-Size (60 words)", res_fix),
    ("Section-Based", res_sec),
]:
  for method, metrics in res_dict.items():
    comp_rows.append({"Chunking": strat, "Retrieval": method, **metrics})

comp_df = pd.DataFrame(comp_rows)
print("\n--- DELIVERABLE 2: FIXED VS SECTION CHUNKING BENCHMARK ---")
display(comp_df)

# ==========================================
# DELIVERABLE 3: CHUNK-SIZE SWEEP (30 TO 120 WORDS)
# ==========================================
sweep_rows = []
for w_size in (30, 60, 90, 120):
  df_tmp = build_fixed_chunks(word_limit=w_size, overlap=10)
  r_tmp, _, _ = eval_retrieval(df_tmp, ans_q)
  sweep_rows.append({
      "Chunk Size (words)": w_size,
      "Num Chunks": len(df_tmp),
      "Hybrid Hit@1 (%)": r_tmp["Hybrid"]["Hit@1 (%)"],
      "Hybrid Hit@3 (%)": r_tmp["Hybrid"]["Hit@3 (%)"],
      "Hybrid MRR": r_tmp["Hybrid"]["MRR"],
  })

sweep_df = pd.DataFrame(sweep_rows)
print("\n--- DELIVERABLE 3: CHUNK-SIZE SWEEP (30 TO 120 WORDS) ---")
display(sweep_df)

sweep_df.set_index("Chunk Size (words)")[
    ["Hybrid Hit@1 (%)", "Hybrid Hit@3 (%)"]
].plot(
    kind="bar",
    figsize=(8, 4),
    color=["#0275d8", "#5cb85c"],
    edgecolor="black",
)
plt.title(
    "Chunk-Size Sweep (30 to 120 Words): Hybrid Retrieval Performance",
    fontweight="bold",
)
plt.ylabel("Score (%)")
plt.xticks(rotation=0)
plt.ylim(0, 105)
plt.tight_layout()
plt.savefig("chunk_sweep.png", dpi=150)
plt.show()

# ========================================
# CELL 3
# ========================================
import numpy as np
import pandas as pd


# True document-wide fixed-size chunker (cuts across section boundaries)
def build_true_fixed_chunks(word_limit=60, overlap=10):
  full_doc = " ".join(clean)
  words = full_doc.split()
  step = max(1, word_limit - overlap)
  chunks = []
  # Track which section ID each word belongs to for accurate Hit@k scoring
  word_secs = []
  for _, row in df_sec.iterrows():
    w_len = len(row["full_text"].split())
    word_secs.extend([row["section"]] * w_len)

  for i in range(0, len(words), step):
    piece = " ".join(words[i : i + word_limit])
    # Primary section of this fixed chunk
    sec_slice = word_secs[i : i + word_limit]
    main_sec = (
        max(set(sec_slice), key=sec_slice.count) if sec_slice else "0.0"
    )
    chunks.append({"section": main_sec, "full_text": piece})
  return pd.DataFrame(chunks)


df_fix60 = build_true_fixed_chunks(word_limit=60, overlap=10)
res_fix, _, _ = eval_retrieval(df_fix60, ans_q)
res_sec, sec_hybrid_scores, sec_d_emb = eval_retrieval(df_sec, ans_q)

comp_rows = []
for strat, res_dict in [
    ("Fixed-Size (60 words)", res_fix),
    ("Section-Based", res_sec),
]:
  for method, metrics in res_dict.items():
    comp_rows.append({"Chunking": strat, "Retrieval": method, **metrics})

comp_df = pd.DataFrame(comp_rows)
print("--- UPDATED DELIVERABLE 2: TRUE FIXED VS SECTION BENCHMARK ---")
display(comp_df)

# Updated Chunk-Size Sweep (30 to 120 words)
sweep_rows = []
for w_size in (30, 60, 90, 120):
  df_tmp = build_true_fixed_chunks(word_limit=w_size, overlap=10)
  r_tmp, _, _ = eval_retrieval(df_tmp, ans_q)
  sweep_rows.append({
      "Chunk Size (words)": w_size,
      "Num Chunks": len(df_tmp),
      "Hybrid Hit@1 (%)": r_tmp["Hybrid"]["Hit@1 (%)"],
      "Hybrid Hit@3 (%)": r_tmp["Hybrid"]["Hit@3 (%)"],
      "Hybrid MRR": r_tmp["Hybrid"]["MRR"],
  })
sweep_df = pd.DataFrame(sweep_rows)
print("\n--- UPDATED DELIVERABLE 3: CHUNK-SIZE SWEEP ---")
display(sweep_df)

# ==========================================
# DELIVERABLE 5: ERROR ANALYSIS + ONE FIX TESTED (BEFORE / AFTER)
# ==========================================
print("\n--- DELIVERABLE 5: RETRIEVAL FAILURE & BEFORE/AFTER FIX ---")
secs = df_sec["section"].tolist()
for qi, row in ans_q.iterrows():
  ranked_idx = np.argsort(-sec_hybrid_scores[qi])
  top1_sec = secs[ranked_idx[0]]
  if top1_sec != str(row["source_section"]):
    print(f"Failed Query: '{row['question']}'")
    print(
        f"  Expected Section: {row['source_section']} | Hybrid Top-1:"
        f" {top1_sec}"
    )
    print(
        "  Failure Tag: RETRIEVAL ERROR (BM25 lexical mismatch diluted dense"
        " similarity)"
    )

# Fix Tested: Weighted Hybrid Fusion (0.8 Dense + 0.2 BM25) instead of 50/50 RRF
s_bm25_sec = compute_bm25_matrix(
    df_sec["full_text"].tolist(), ans_q["question"].tolist()
)
q_emb_ans = embed_model.encode(
    ans_q["question"].tolist(),
    normalize_embeddings=True,
    show_progress_bar=False,
)
s_dense_sec = q_emb_ans @ sec_d_emb.T
# Normalize BM25 to [0, 1] and weight 0.8 Dense + 0.2 BM25
s_bm25_norm = s_bm25_sec / (s_bm25_sec.max(axis=1, keepdims=True) + 1e-9)
s_weighted = 0.8 * s_dense_sec + 0.2 * s_bm25_norm

after_hits = sum(
    1
    for qi, true_sec in enumerate(ans_q["source_section"].astype(str))
    if secs[np.argmax(s_weighted[qi])] == true_sec
)
before_hits = int(round(res_sec["Hybrid"]["Hit@1 (%)"] / 100 * len(ans_q)))
print(
    f"\nFix Effect (Weighted Hybrid 0.8 Dense + 0.2 BM25): Hit@1 improved from"
    f" {before_hits}/{len(ans_q)} ({res_sec['Hybrid']['Hit@1 (%)']}%) ->"
    f" {after_hits}/{len(ans_q)} ({after_hits/len(ans_q)*100:.1f}%)"
)
