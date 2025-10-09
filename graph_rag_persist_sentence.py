# .venv\Scripts\activate
# graph_rag_persist_sentence.py
"""
Graph-RAG (persistent) — Chroma + SentenceTransformers + Qwen small
- Persists: ./chroma_db (Chroma), corpus.json, embeddings.npy, graph.gpickle
- On first run builds and saves; subsequent runs load saved data and skip rebuild.
- Produces one concise sentence answer per query (no doc dump).
"""
import os, sys, json, time
from typing import List, Dict, Set
import numpy as np
from sentence_transformers import SentenceTransformer
import networkx as nx
from sklearn.metrics.pairwise import cosine_similarity
import chromadb
from chromadb.config import Settings
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
import torch

# ------------- CONFIG -------------
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
QWEN_MODEL = "Qwen/Qwen3-0.6B"   # pick a Qwen small that fits on 8GB GPU
DOCS_PATH = "data/docs.txt"
CHROMA_PERSIST_DIR = "chroma_db"
CORPUS_JSON = "corpus.json"
EMBS_NPY = "embeddings.npy"
GRAPH_GP = "graph.gpickle"

CHUNK_SIZE = 400
TOP_K = 50  # Retrieve more chunks to search broadly across all documents
GRAPH_K = 3
EXPAND_HOPS = 2  # Expand more to cover more related chunks
MAX_CONTEXT_CHUNKS = 30  # Allow more context chunks for comprehensive answer
# -----------------------------------

def debug(msg): print(f"[DEBUG] {msg}", flush=True)

def load_docs(path: str) -> List[str]:
    if not os.path.exists(path):
        print(f"Missing {path}. Create it with one paragraph per line and re-run.")
        sys.exit(1)
    with open(path, "r", encoding="utf-8") as f:
        return [l.strip() for l in f if l.strip()]

def chunk_doc(text: str, chunk_size: int = CHUNK_SIZE) -> List[str]:
    chunks, start = [], 0
    L = len(text)
    while start < L:
        c = text[start:start+chunk_size].strip()
        if c: chunks.append(c)
        start += chunk_size
    return chunks

def build_corpus_from_docs(docs: List[str]) -> List[Dict]:
    corpus = []
    for i, d in enumerate(docs):
        for j, ch in enumerate(chunk_doc(d)):
            corpus.append({"id": f"doc{i}_chunk{j}", "text": ch, "source_doc": i})
    return corpus

def save_corpus_and_embeddings(corpus: List[Dict], embeddings: np.ndarray):
    # save corpus metadata
    with open(CORPUS_JSON, "w", encoding="utf-8") as f:
        json.dump(corpus, f, ensure_ascii=False, indent=2)
    # save embeddings as numpy file
    np.save(EMBS_NPY, embeddings)

def load_corpus_and_embeddings():
    with open(CORPUS_JSON, "r", encoding="utf-8") as f:
        corpus = json.load(f)
    embeddings = np.load(EMBS_NPY)
    return corpus, embeddings

def build_or_load_chroma(corpus_texts: List[str], embeddings: np.ndarray, ids: List[str]):
    """
    Uses the new PersistentClient API. If Chroma DB is empty it will add embeddings.
    """
    # <-- REPLACED: use PersistentClient(path=...) instead of Client(Settings(...)) -->
    # create a persistent client that stores files under CHROMA_PERSIST_DIR
    client = chromadb.PersistentClient(path=CHROMA_PERSIST_DIR)

    coll_name = "graph_rag_collection"

    # Prefer get_or_create_collection if available (newer API)
    if hasattr(client, "get_or_create_collection"):
        collection = client.get_or_create_collection(coll_name)
    else:
        # fallback: try to get, else create
        try:
            collection = client.get_collection(coll_name)
        except Exception:
            collection = client.create_collection(name=coll_name)

    # If empty and we have embeddings, add them
    if collection.count() == 0 and embeddings is not None:
        print("Adding embeddings to Chroma (first-run)...")
        emb_list = [e.tolist() for e in embeddings]
        collection.add(ids=ids, documents=corpus_texts, embeddings=emb_list,
                       metadatas=[{"source":"local"}]*len(ids))
        # persist changes (PersistentClient will persist automatically, but explicit persist is safe)
        try:
            client.persist()
        except Exception:
            pass
    else:
        print(f"Chroma collection already has {collection.count()} items — skipping add.")
    return client, collection

def build_semantic_graph(corpus: List[Dict], embeddings: np.ndarray, k: int = GRAPH_K):
    """
    Build (or load) a semantic graph. This version is robust across NetworkX versions:
    - tries nx.read_gpickle / nx.write_gpickle
    - falls back to networkx.readwrite.gpickle functions
    - final fallback uses pickle.dump / pickle.load
    """
    # try loading existing graph first
    if os.path.exists(GRAPH_GP):
        debug("Loading existing graph from disk.")
        # try the common NetworkX helpers first
        try:
            G = nx.read_gpickle(GRAPH_GP)
            return G
        except Exception:
            pass
        # try the readwrite.gpickle module
        try:
            from networkx.readwrite import gpickle as nx_gpickle
            G = nx_gpickle.read_gpickle(GRAPH_GP)
            return G
        except Exception:
            pass
        # final fallback: plain pickle (handles pickled gpickle file)
        try:
            import pickle
            with open(GRAPH_GP, "rb") as f:
                G = pickle.load(f)
            return G
        except Exception as e:
            debug(f"Failed to load existing graph with multiple methods: {e}")
            # continue to rebuild below if loading failed

    # If we get here, build the graph from embeddings
    print("Building semantic graph (this may take a moment)...")
    G = nx.Graph()
    n = len(corpus)
    sims = cosine_similarity(embeddings)
    for i, node in enumerate(corpus):
        G.add_node(i, **node)
    for i in range(n):
        row = sims[i]
        idxs = np.argsort(-row)
        added = 0
        for idx in idxs:
            if idx == i:
                continue
            G.add_edge(i, idx, weight=float(row[idx]))
            added += 1
            if added >= k:
                break

    # persist graph: try multiple ways to write
    try:
        nx.write_gpickle(G, GRAPH_GP)
        debug(f"Graph saved to {GRAPH_GP} via nx.write_gpickle")
        return G
    except Exception:
        pass
    try:
        from networkx.readwrite import gpickle as nx_gpickle
        nx_gpickle.write_gpickle(G, GRAPH_GP)
        debug(f"Graph saved to {GRAPH_GP} via networkx.readwrite.gpickle")
        return G
    except Exception:
        pass
    try:
        import pickle
        with open(GRAPH_GP, "wb") as f:
            pickle.dump(G, f)
        debug(f"Graph saved to {GRAPH_GP} via pickle.dump (fallback)")
        return G
    except Exception as e:
        debug(f"Failed to save graph with multiple methods: {e}")
        return G

def retrieve_with_chroma(query: str, embed_model, collection, top_k=TOP_K):
    q_emb = embed_model.encode([query], convert_to_numpy=True).astype("float32")
    res = collection.query(query_embeddings=q_emb.tolist(), n_results=top_k)
    ids = res.get("ids", [[]])[0]
    docs = res.get("documents", [[]])[0]
    distances = res.get("distances", [[]])[0]
    return ids, distances, docs, q_emb

def retrieve_then_expand(query: str, embed_model, collection, corpus: List[Dict], embeddings: np.ndarray, G: nx.Graph, top_k=TOP_K, hops=EXPAND_HOPS):
    ids, dists, docs, q_emb = retrieve_with_chroma(query, embed_model, collection, top_k=top_k)
    idx_map = {c["id"]: idx for idx, c in enumerate(corpus)}
    seed_idxs = [idx_map[id_] for id_ in ids if id_ in idx_map]
    result_set: Set[int] = set(seed_idxs)
    frontier = set(seed_idxs)
    for _ in range(hops):
        new_frontier = set()
        for node in frontier:
            for nb in G.neighbors(node):
                if nb not in result_set:
                    new_frontier.add(nb)
        result_set.update(new_frontier)
        frontier = new_frontier
    # rerank by cosine to query
    q_norm = q_emb / (np.linalg.norm(q_emb, axis=1, keepdims=True) + 1e-12)
    candidates = []
    for idx in result_set:
        emb = embeddings[idx:idx+1]
        sim = float(np.dot(q_norm, (emb / (np.linalg.norm(emb, axis=1, keepdims=True)+1e-12)).T))
        candidates.append((idx, sim, corpus[idx]["text"], corpus[idx]["id"]))
    candidates.sort(key=lambda x: -x[1])
    return candidates

def build_generator(model_name: str):
    print(f"Loading generator model {model_name} ... (may take a while)")
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        trust_remote_code=True,
        device_map="auto",
        torch_dtype=torch.float16,
        low_cpu_mem_usage=True
    )
    gen = pipeline("text-generation", model=model, tokenizer=tokenizer, device_map="auto")
    return gen

def generate_one_sentence(generator, query: str, contexts: List[str], max_new_tokens: int = 100):
    prompt = (
        "Using only the passages below, answer the question in **one concise sentence**. "
        "Search through ALL the passages carefully to find the most relevant information. "
        "If you cannot find the answer in the passages, reply exactly: \"I don't know from the provided context.\"\n\n"
        f"Passages:\n{'\n\n---\n\n'.join(contexts)}\n\nQuestion: {query}\n\nOne-sentence answer:"
    )
    # Add stopping criteria to prevent repetition
    out = generator(
        prompt, 
        max_new_tokens=max_new_tokens, 
        do_sample=False, 
        return_full_text=False,
        num_return_sequences=1,
        eos_token_id=generator.tokenizer.eos_token_id,
        pad_token_id=generator.tokenizer.eos_token_id,
        repetition_penalty=1.2  # Penalize repetition
    )
    txt = out[0].get("generated_text") if "generated_text" in out[0] else out[0].get("text","")
    
    # Post-process to extract only the first sentence and remove repetitions
    txt = txt.strip()
    
    # Split by common sentence endings and take only the first sentence
    for delimiter in ['. ', '.\n', '? ', '?\n', '! ', '!\n']:
        if delimiter in txt:
            txt = txt.split(delimiter)[0] + delimiter.strip()
            break
    
    # If "I don't know" appears, ensure we only keep the first occurrence
    if "I don't know" in txt.lower():
        # Find the first occurrence and cut off everything after it completes
        idx = txt.lower().find("i don't know")
        if idx != -1:
            # Extract from that point and find the end of the sentence
            remaining = txt[idx:]
            for end_char in ['.', '?', '!']:
                if end_char in remaining:
                    remaining = remaining[:remaining.index(end_char) + 1]
                    break
            txt = remaining
    
    return txt.strip()

def main():
    print("Graph-RAG persistent (sentence answers).")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    debug(f"torch.cuda.is_available = {torch.cuda.is_available()}, device = {device}")

    # If corpus+emb exist, load them; otherwise build from data/docs.txt
    if os.path.exists(CORPUS_JSON) and os.path.exists(EMBS_NPY):
        debug("Found saved corpus and embeddings — loading from disk.")
        corpus, embeddings = load_corpus_and_embeddings()
    else:
        docs = load_docs(DOCS_PATH)
        corpus = build_corpus_from_docs(docs)
        texts = [c["text"] for c in corpus]
        debug("Loading embedder to compute embeddings for the first time (GPU will be used if available)...")
        embed_model = SentenceTransformer(EMBED_MODEL, device=device)
        embeddings = embed_model.encode(texts, convert_to_numpy=True, show_progress_bar=True)
        if embeddings.dtype != np.float32:
            embeddings = embeddings.astype("float32")
        save_corpus_and_embeddings(corpus, embeddings)
        debug(f"Saved {len(corpus)} chunks and embeddings to disk.")

    texts = [c["text"] for c in corpus]
    ids = [c["id"] for c in corpus]

    # Chroma create or load (if embeddings were just computed we pass them; else pass None and Chroma should already be populated)
    embed_model = SentenceTransformer(EMBED_MODEL, device=device)  # needed for query embedding even if we loaded embs
    # If embeddings loaded from disk, pass them to ensure Chroma has entries; create_or_load will only add if empty.
    client, collection = build_or_load_chroma(texts, embeddings if 'embeddings' in locals() else None, ids)

    # Graph - will load or build-and-save inside function
    G = build_semantic_graph(corpus, np.load(EMBS_NPY), k=GRAPH_K)

    # Generator model (Qwen small) - GPU via device_map auto
    try:
        gen = build_generator(QWEN_MODEL)
    except Exception as e:
        print("Failed to load Qwen on GPU; attempting CPU fallback (slower). Exception:", e)
        try:
            gen = pipeline("text-generation", model=QWEN_MODEL, tokenizer=QWEN_MODEL, device=-1)
        except Exception as e2:
            print("Could not load generator model. Exiting. Error:", e2)
            sys.exit(1)

    print("\nReady. Type queries (type 'exit' to quit). The answer will be a single concise sentence.\n")
    while True:
        q = input("Query> ").strip()
        if q.lower() in ("exit","quit"):
            break
        t0 = time.time()
        candidates = retrieve_then_expand(q, embed_model, collection, corpus, np.load(EMBS_NPY), G, top_k=TOP_K, hops=EXPAND_HOPS)
        if not candidates:
            print("No relevant passages found.")
            continue
        top = candidates[:MAX_CONTEXT_CHUNKS]
        context_texts = [c[2] for c in top]
        ans = generate_one_sentence(gen, q, context_texts)
        t1 = time.time()
        print("\n=== One-sentence Answer ===\n")
        print(ans)
        print(f"\n(Elapsed: {t1-t0:.2f}s)\n")
    print("Goodbye.")

if __name__ == "__main__":
    main()
