import os
import json
import numpy as np

from rag.embeddings import generate_embeddings


VECTOR_DIR = "data/vector_store"

os.makedirs(VECTOR_DIR, exist_ok=True)

VECTOR_PATH = os.path.join(VECTOR_DIR, "embeddings.npy")

CHUNKS_PATH = os.path.join(VECTOR_DIR, "chunks.json")


def create_vector_store(chunks):

    texts = [chunk["text"] for chunk in chunks]

    embeddings = generate_embeddings(texts)

    vectors = np.array(embeddings, dtype=np.float32)

    np.save(VECTOR_PATH, vectors)

    with open(CHUNKS_PATH, "w", encoding="utf-8") as file:

        json.dump(chunks, file, ensure_ascii=False, indent=4)

    return len(chunks)


def similarity_search(query, top_k=4):

    if not os.path.exists(VECTOR_PATH):

        return []

    vectors = np.load(VECTOR_PATH)

    with open(CHUNKS_PATH, "r", encoding="utf-8") as file:

        chunks = json.load(file)

    query_embedding = np.array(
        generate_embeddings([query])[0],
        dtype=np.float32
    )

    # Cosine similarity

    vector_norms = np.linalg.norm(vectors, axis=1)
    query_norm = np.linalg.norm(query_embedding)

    scores = np.dot(vectors, query_embedding) / (
        vector_norms * query_norm + 1e-10
    )

    top_indices = np.argsort(scores)[::-1][:top_k]

    results = []

    for index in top_indices:

        results.append({
            "text": chunks[index]["text"],
            "page": chunks[index]["page"],
            "score": float(scores[index])
        })

    return results