import base64
import json
import os
import time
import numpy as np
from google import genai
from google.genai import types

EMB_MODEL = "gemini-embedding-001"
BATCH_SIZE = 50


def main():
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("Установите переменную окружения GEMINI_API_KEY")

    with open("chunks.json", encoding="utf-8") as f:
        chunks = json.load(f)

    client = genai.Client(api_key=api_key)
    all_vecs = []

    for start in range(0, len(chunks), BATCH_SIZE):
        batch = chunks[start : start + BATCH_SIZE]
        texts = [
            f"[{c.get('doc', '')}] ({c.get('id', '')}) {c.get('text', '')}".strip()
            for c in batch
        ]
        res = client.models.embed_content(
            model=EMB_MODEL,
            contents=texts,
            config=types.EmbedContentConfig(task_type="RETRIEVAL_DOCUMENT"),
        )
        for emb in res.embeddings:
            all_vecs.append(np.array(emb.values, dtype="float32"))
        print(f"Обработано {min(start + BATCH_SIZE, len(chunks))}/{len(chunks)}")
        time.sleep(0.5)

    matrix = np.vstack(all_vecs).astype("float32")
    n_rows, n_cols = matrix.shape
    b64_str = base64.b64encode(matrix.tobytes()).decode("ascii")

    with open("vectors_b64.txt", "w", encoding="ascii") as f:
        f.write(f"{n_rows} {n_cols}\n")
        f.write(b64_str)

    print(f"Готово: vectors_b64.txt сохранён ({n_rows}x{n_cols})")


if __name__ == "__main__":
    main()
