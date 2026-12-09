import json
import sys

from encoder import load_model


chunks = [json.loads(line) for line in sys.stdin.buffer if line.strip()]
if not chunks:
    raise SystemExit("No visible chunks received from PostgreSQL")

model = load_model()

question = "Можно ли на тарифе Team загрузить файл размером 800 МиБ?"
passages = [f"passage: {c['title']}\n{c['chunk_text']}" for c in chunks]

passage_vectors = model.encode(passages, normalize_embeddings=True)
query_vector = model.encode(f"query: {question}", normalize_embeddings=True)
scores = passage_vectors @ query_vector

print(f"Chunks: {len(chunks)}, dimensions: {query_vector.size}")
for rank, index in enumerate(scores.argsort()[::-1][:3], start=1):
    chunk = chunks[index]
    print(
        f"{rank}. {chunk['document_id']} v{chunk['version']} "
        f"chunk={chunk['chunk_id']} score={scores[index]:.4f}"
    )