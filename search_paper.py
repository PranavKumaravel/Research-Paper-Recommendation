from pdf_parser import extract_text
from embeddings import PaperEmbedder
from vector_store import VectorStore


INDEX_FILE = "faiss_index/papers.index"
METADATA_FILE = "faiss_index/papers.pkl"


def search_similar_papers(pdf_path):

    embedder = PaperEmbedder()

    store = VectorStore(
        dimension=384
    )

    store.load(
        INDEX_FILE,
        METADATA_FILE
    )

    text = extract_text(
        pdf_path
    )

    text = text[:5000]

    query_embedding = (
        embedder.embed(
            text
        )
    )

    results = store.search(
        query_embedding,
        top_k=5
    )

    print("\nMost Similar Papers\n")

    for rank, (paper, distance) in enumerate(
        results,
        start=1
    ):

        print(
            f"{rank}. {paper}"
        )

        print(
            f"   Distance: {distance:.2f}"
        )

        print()


if __name__ == "__main__":

    pdf_path = (
        "papers/query.pdf"
    )

    search_similar_papers(
        pdf_path
    )