from sentence_transformers import SentenceTransformer


MODEL_NAME = "sentence-transformers/all-mpnet-base-v2"


class WisdomEmbedder:

    def __init__(self):
        print(f"Loading embedding model: {MODEL_NAME}")

        self.model = SentenceTransformer(MODEL_NAME)

    def encode(self, texts):
        """
        Convert a list of texts into embeddings.
        """

        embeddings = self.model.encode(
            texts,
            batch_size=32,
            show_progress_bar=True,
            normalize_embeddings=True
        )

        return embeddings

    def encode_query(self, query):
        """
        Convert one user question into an embedding.
        """

        embedding = self.model.encode(
            [query],
            normalize_embeddings=True
        )

        return embedding