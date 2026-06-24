from sentence_transformers import SentenceTransformer


class PaperEmbedder:

    def __init__(self):

        self.model = SentenceTransformer(
            "sentence-transformers/all-MiniLM-L6-v2"
        )

    def embed(self, text):

        embedding = self.model.encode(
            text,
            convert_to_numpy=True
        )

        return embedding


if __name__ == "__main__":

    embedder = PaperEmbedder()

    sample_text = """
    Transformers are deep learning models
    used in natural language processing.
    """

    embedding = embedder.embed(
        sample_text
    )

    print(
        "Embedding Shape:",
        embedding.shape
    )