"""
Single-hop 2-stage retrieval pipeline (bi-encoder + qwen-reranker bi-encoder)
- Data gen: local vLLM (OpenAI-compatible) generates queries per doc
- Index: Chroma
- Stage 1: supervised contrastive bi-encoder (SentenceTransformers)
- Stage 2: reranker bi-encoder trained on (q, d+, d-) pairs
- Optional: RLVR (bandit REINFORCE) to optimize Recall@k on mined candidates

Deps:
  pip install -U "sentence-transformers>=3.0.0" torch chromadb openai tqdm numpy
Optional (better batching):
  pip install accelerate

Assumptions:
- Your vLLM exposes OpenAI API at VLLM_BASE_URL, e.g. http://localhost:8000/v1
- Your corpus is a list of dicts: {"doc_id": "...", "text": "...", "title": "..."}
"""
import os, json, random
from dataclasses import dataclass
from typing import List, Dict, Any, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

import chromadb
from chromadb.config import Settings

from openai import OpenAI

from sentence_transformers import SentenceTransformer
from sentence_transformers.util import cos_sim


# -----------------------------
# Config
# -----------------------------
VLLM_BASE_URL = os.environ.get("VLLM_BASE_URL", "http://localhost:8000/v1")
VLLM_API_KEY = os.environ.get("VLLM_API_KEY", "EMPTY")  # vLLM often ignores
VLLM_MODEL = os.environ.get("VLLM_MODEL", "your-local-llm-name")

CHROMA_DIR = os.environ.get("CHROMA_DIR", "./chroma_db")
CHROMA_COLLECTION = os.environ.get("CHROMA_COLLECTION", "docs")

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Bi-encoder (stage 1)
BI_ENCODER_NAME = os.environ.get("BI_ENCODER_NAME", "sentence-transformers/all-MiniLM-L6-v2")
# "Reranker bi-encoder" (stage 2): a HF/SBERT-compatible encoder. Replace with your Qwen reranker bi-encoder.
RERANKER_NAME = os.environ.get("RERANKER_NAME", "sentence-transformers/all-MiniLM-L6-v2")

SEED = 7
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)


# -----------------------------
# Utilities
# -----------------------------
def chunk_text(text: str, max_chars: int = 2000) -> List[str]:
    text = text.strip()
    if len(text) <= max_chars:
        return [text]
    chunks, start = [], 0
    while start < len(text):
        end = min(len(text), start + max_chars)
        chunks.append(text[start:end])
        start = end
    return chunks

def batched(iterable, batch_size: int):
    buf = []
    for x in iterable:
        buf.append(x)
        if len(buf) == batch_size:
            yield buf
            buf = []
    if buf:
        yield buf


# -----------------------------
# 1) Synthetic query generation (vLLM)
# -----------------------------
QUERY_PROMPT = """You generate realistic user search queries that this document can answer.
Return ONLY a JSON array of strings (queries). No extra text.

Document:
TITLE: {title}
TEXT: {text}
"""

def generate_queries_for_doc(client: OpenAI, title: str, text: str, n_queries: int = 20) -> List[str]:
    # You can tune the prompt to ask for diversity + short queries.
    prompt = QUERY_PROMPT.format(title=title or "", text=text[:4000])
    resp = client.chat.completions.create(
        model=VLLM_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.8,
        max_tokens=800,
    )
    content = resp.choices[0].message.content.strip()
    try:
        arr = json.loads(content)
        arr = [q.strip() for q in arr if isinstance(q, str) and q.strip()]
    except Exception:
        # fallback: naive line split
        arr = [ln.strip("- •\t ").strip() for ln in content.splitlines() if ln.strip()]
    # cap / shuffle
    random.shuffle(arr)
    return arr[:n_queries]

def build_synth_dataset(
    docs: List[Dict[str, Any]],
    out_jsonl: str,
    n_queries_per_doc: int = 20,
    max_docs: int = None,
):
    client = OpenAI(base_url=VLLM_BASE_URL, api_key=VLLM_API_KEY)
    os.makedirs(os.path.dirname(out_jsonl) or ".", exist_ok=True)

    with open(out_jsonl, "w", encoding="utf-8") as f:
        for i, d in enumerate(tqdm(docs[:max_docs] if max_docs else docs, desc="Generating queries")):
            title = d.get("title", "")
            # If docs are long, you can generate queries from a representative chunk or summary.
            text = d["text"]
            queries = generate_queries_for_doc(client, title, text, n_queries=n_queries_per_doc)
            for q in queries:
                ex = {"query": q, "pos_doc_id": d["doc_id"]}
                f.write(json.dumps(ex, ensure_ascii=False) + "\n")


# -----------------------------
# 2) Chroma indexing
# -----------------------------
def chroma_client():
    return chromadb.PersistentClient(
        path=CHROMA_DIR,
        settings=Settings(anonymized_telemetry=False),
    )

def index_docs_in_chroma(
    docs: List[Dict[str, Any]],
    embedder: SentenceTransformer,
    collection_name: str = CHROMA_COLLECTION,
):
    client = chroma_client()
    col = client.get_or_create_collection(collection_name)

    # store as chunks (optional). For single-hop basic setup, store whole doc.
    ids, texts, metas = [], [], []
    for d in docs:
        ids.append(d["doc_id"])
        texts.append(d["text"])
        metas.append({"title": d.get("title", "")})

    # avoid re-adding duplicates (simple check)
    # For production: use col.get(ids=...) with try/except; kept minimal here.
    embs = embedder.encode(texts, batch_size=64, normalize_embeddings=True, show_progress_bar=True)
    col.upsert(ids=ids, documents=texts, metadatas=metas, embeddings=embs.tolist())
    return col

def chroma_retrieve(col, query: str, embedder: SentenceTransformer, top_k: int = 50) -> List[Tuple[str, float]]:
    q_emb = embedder.encode([query], normalize_embeddings=True)[0].tolist()
    res = col.query(query_embeddings=[q_emb], n_results=top_k, include=["distances", "ids"])
    # Chroma returns distances; for cosine it’s often (1 - cosine_sim) depending on setup.
    # We'll convert to a "score" as negative distance for ranking convenience.
    ids = res["ids"][0]
    dists = res["distances"][0]
    return [(doc_id, -float(dist)) for doc_id, dist in zip(ids, dists)]


# -----------------------------
# 3) Stage-1 supervised contrastive bi-encoder training
#    (InfoNCE on positives vs in-batch negatives)
# -----------------------------
@dataclass
class TrainCfg:
    lr: float = 2e-5
    batch_size: int = 32
    epochs: int = 1
    max_steps: int = None
    grad_clip: float = 1.0

def load_pairs(jsonl_path: str) -> List[Dict[str, str]]:
    pairs = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            pairs.append(json.loads(line))
    return pairs

def train_biencoder_contrastive(
    pairs: List[Dict[str, str]],
    doc_text_by_id: Dict[str, str],
    model_name: str,
    out_dir: str,
    cfg: TrainCfg = TrainCfg(),
):
    os.makedirs(out_dir, exist_ok=True)
    model = SentenceTransformer(model_name, device=DEVICE)
    model.train()

    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr)

    steps = 0
    for epoch in range(cfg.epochs):
        random.shuffle(pairs)
        for batch in tqdm(list(batched(pairs, cfg.batch_size)), desc=f"Bi-enc epoch {epoch+1}"):
            queries = [x["query"] for x in batch]
            pos_docs = [doc_text_by_id[x["pos_doc_id"]] for x in batch]

            q_emb = model.encode(queries, convert_to_tensor=True, normalize_embeddings=True)
            d_emb = model.encode(pos_docs, convert_to_tensor=True, normalize_embeddings=True)

            # InfoNCE: similarity matrix (B x B), correct is diagonal
            sims = q_emb @ d_emb.T  # cosine because normalized
            labels = torch.arange(sims.size(0), device=sims.device)
            loss = F.cross_entropy(sims, labels)

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            opt.step()

            steps += 1
            if cfg.max_steps and steps >= cfg.max_steps:
                break
        if cfg.max_steps and steps >= cfg.max_steps:
            break

    model.save(out_dir)
    return out_dir


# -----------------------------
# 4) Stage-2 reranker (bi-encoder) training with mined hard negatives
# -----------------------------
def mine_hard_negatives(
    pairs: List[Dict[str, str]],
    col,
    bi_encoder: SentenceTransformer,
    top_k: int = 50,
    n_negs: int = 5,
) -> List[Dict[str, Any]]:
    mined = []
    for ex in tqdm(pairs, desc="Mining negatives"):
        q = ex["query"]
        pos_id = ex["pos_doc_id"]
        cands = chroma_retrieve(col, q, bi_encoder, top_k=top_k)
        negs = [doc_id for doc_id, _ in cands if doc_id != pos_id]
        if not negs:
            continue
        random.shuffle(negs)
        mined.append({"query": q, "pos_doc_id": pos_id, "neg_doc_ids": negs[:n_negs]})
    return mined

def train_biencoder_pairwise(
    mined: List[Dict[str, Any]],
    doc_text_by_id: Dict[str, str],
    model_name: str,
    out_dir: str,
    cfg: TrainCfg = TrainCfg(lr=2e-5, batch_size=16, epochs=1),
    margin: float = 0.0,  # optional margin ranking
):
    os.makedirs(out_dir, exist_ok=True)
    model = SentenceTransformer(model_name, device=DEVICE)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr)

    steps = 0
    for epoch in range(cfg.epochs):
        random.shuffle(mined)
        for batch in tqdm(list(batched(mined, cfg.batch_size)), desc=f"Reranker epoch {epoch+1}"):
            # Flatten batch into triples (q, d+, d-)
            qs, dpos, dneg = [], [], []
            for ex in batch:
                q = ex["query"]
                pos = doc_text_by_id[ex["pos_doc_id"]]
                for neg_id in ex["neg_doc_ids"]:
                    qs.append(q)
                    dpos.append(pos)
                    dneg.append(doc_text_by_id[neg_id])

            q_emb = model.encode(qs, convert_to_tensor=True, normalize_embeddings=True)
            pos_emb = model.encode(dpos, convert_to_tensor=True, normalize_embeddings=True)
            neg_emb = model.encode(dneg, convert_to_tensor=True, normalize_embeddings=True)

            pos_s = (q_emb * pos_emb).sum(dim=1)
            neg_s = (q_emb * neg_emb).sum(dim=1)

            # Pairwise logistic loss (stable)
            loss = F.softplus(neg_s - pos_s + margin).mean()

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            opt.step()

            steps += 1
            if cfg.max_steps and steps >= cfg.max_steps:
                break
        if cfg.max_steps and steps >= cfg.max_steps:
            break

    model.save(out_dir)
    return out_dir


# -----------------------------
# 5) Optional RLVR bandit fine-tune for bi-encoder
#    Reward: 1 if gold doc in top_k candidates retrieved from Chroma, else 0
#    Policy: softmax over candidate scores; sample 1 doc (or top-k sampling)
# -----------------------------
def rlvr_finetune_biencoder(
    pairs: List[Dict[str, str]],
    doc_text_by_id: Dict[str, str],
    col,
    model_dir_or_name: str,
    out_dir: str,
    top_k_candidates: int = 50,
    lr: float = 1e-6,
    batch_size: int = 16,
    steps: int = 500,
):
    os.makedirs(out_dir, exist_ok=True)
    model = SentenceTransformer(model_dir_or_name, device=DEVICE)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr)

    # Simple moving average baseline
    baseline = 0.0
    beta = 0.95

    rng = random.Random(SEED)
    for step in tqdm(range(steps), desc="RLVR"):
        batch = [pairs[rng.randrange(len(pairs))] for _ in range(batch_size)]
        losses = []
        rewards = []

        for ex in batch:
            q = ex["query"]
            pos_id = ex["pos_doc_id"]

            # Candidate set via current Chroma index (built from bi-encoder embeddings).
            # (In practice you may re-index periodically if policy changes a lot.)
            cands = chroma_retrieve(col, q, model, top_k=top_k_candidates)
            cand_ids = [cid for cid, _ in cands]
            cand_texts = [doc_text_by_id[cid] for cid in cand_ids]

            q_emb = model.encode([q], convert_to_tensor=True, normalize_embeddings=True)  # (1, D)
            d_emb = model.encode(cand_texts, convert_to_tensor=True, normalize_embeddings=True)  # (K, D)
            scores = (q_emb @ d_emb.T).squeeze(0)  # (K,)

            probs = torch.softmax(scores, dim=0)
            # sample 1 doc
            idx = torch.multinomial(probs, num_samples=1).item()
            chosen_id = cand_ids[idx]

            r = 1.0 if chosen_id == pos_id else 0.0
            rewards.append(r)

            # REINFORCE loss with baseline: -(r - b) * log pi(a)
            logp = torch.log(probs[idx] + 1e-12)
            adv = (r - baseline)
            losses.append(-adv * logp)

        batch_loss = torch.stack(losses).mean()
        opt.zero_grad(set_to_none=True)
        batch_loss.backward()
        opt.step()

        # update baseline
        avg_r = float(np.mean(rewards))
        baseline = beta * baseline + (1 - beta) * avg_r

    model.save(out_dir)
    return out_dir


# -----------------------------
# 6) End-to-end orchestration
# -----------------------------
def run_pipeline(
    docs: List[Dict[str, Any]],
    synth_jsonl: str = "./data/synth_pairs.jsonl",
    bi_out: str = "./models/bi_encoder",
    rr_out: str = "./models/qwen_reranker_bi",
    do_rlvr: bool = False,
):
    # 0) Prep maps
    doc_text_by_id = {d["doc_id"]: d["text"] for d in docs}

    # 1) Generate synthetic (q, pos_doc_id)
    if not os.path.exists(synth_jsonl):
        build_synth_dataset(docs, synth_jsonl, n_queries_per_doc=20)

    pairs = load_pairs(synth_jsonl)

    # 2) Train bi-encoder (contrastive)
    train_biencoder_contrastive(
        pairs, doc_text_by_id,
        model_name=BI_ENCODER_NAME,
        out_dir=bi_out,
        cfg=TrainCfg(lr=2e-5, batch_size=32, epochs=1),
    )
    bi_encoder = SentenceTransformer(bi_out, device=DEVICE)

    # 3) Index docs in Chroma using trained bi-encoder
    col = index_docs_in_chroma(docs, bi_encoder, collection_name=CHROMA_COLLECTION)

    # 4) Mine negatives using current bi-encoder+Chroma
    mined = mine_hard_negatives(pairs, col, bi_encoder, top_k=50, n_negs=5)

    # 5) Train reranker bi-encoder (qwen-reranker-style encoder)
    train_biencoder_pairwise(
        mined, doc_text_by_id,
        model_name=RERANKER_NAME,
        out_dir=rr_out,
        cfg=TrainCfg(lr=2e-5, batch_size=8, epochs=1),
    )

    # 6) Optional RLVR fine-tune bi-encoder on Recall behavior
    if do_rlvr:
        rlvr_finetune_biencoder(
            pairs, doc_text_by_id, col,
            model_dir_or_name=bi_out,
            out_dir=bi_out + "_rlvr",
            top_k_candidates=50,
            lr=1e-6,
            batch_size=16,
            steps=500,
        )

    print("Done.")
    print("Bi-encoder:", bi_out)
    print("Reranker bi-encoder:", rr_out)


# -----------------------------
# Example usage
# -----------------------------
if __name__ == "__main__":
    # Replace with your loader
    # docs = [{"doc_id":"d1","title":"...","text":"..."}, ...]
    docs = []  # <-- load your 10k docs here

    if not docs:
        raise SystemExit("Load your docs into `docs` first.")

    run_pipeline(docs, do_rlvr=False)