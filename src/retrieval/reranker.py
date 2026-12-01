
import time
from sentence_transformers import CrossEncoder


MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"


class WisdomReranker:

    def __init__(self, max_candidates=10, batch_size=8):

        print(f"Loading reranker model: {MODEL_NAME}")

        self.model = CrossEncoder(MODEL_NAME)

        self.max_candidates = max_candidates
        self.batch_size = batch_size

        # Warm up the model once during initialization.
        warmup_start = time.perf_counter()

        self.model.predict(
            [("wisdom", "A sample passage for model initialization.")],
            show_progress_bar=False
        )

        print(
            f"Reranker warm-up completed in "
            f"{time.perf_counter() - warmup_start:.2f} seconds.",
            flush=True
        )

    def rerank(self, query, results, top_k=5):

        if not results:
            return []

        start_time = time.perf_counter()

        candidates = results[:self.max_candidates]

        print(
            f"\nCross-encoder candidates: "
            f"{len(candidates)} / {len(results)}"
        )

        pairs = [
            (query, str(result.get("text", "")))
            for result in candidates
        ]

        scores = self.model.predict(
            pairs,
            batch_size=self.batch_size,
            show_progress_bar=False
        )

        reranked = []

        for result, score in zip(candidates, scores):

            item = result.copy()
            item["rerank_score"] = float(score)

            reranked.append(item)

        reranked.sort(
            key=lambda item: item["rerank_score"],
            reverse=True
        )

        elapsed = time.perf_counter() - start_time

        print(
            f"Cross-encoder completed in {elapsed:.2f} seconds.",
            flush=True
        )

        return reranked[:top_k]
