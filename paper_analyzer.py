from pdf_parser import extract_text
from embeddings import PaperEmbedder
from vector_store import VectorStore
from summarizer import PaperSummarizer


INDEX_FILE = "faiss_index/papers.index"
METADATA_FILE = "faiss_index/papers.pkl"


def analyze_paper(pdf_path):

    print("\nExtracting Text...")

    text = extract_text(pdf_path)

    text = text[:5000]

    print("Generating Summary...")

    summarizer = PaperSummarizer()

    summary = summarizer.summarize(
        text
    )

    print("\nSUMMARY\n")
    print(summary)

    print("\nFinding Similar Papers...\n")

    embedder = PaperEmbedder()

    query_embedding = embedder.embed(
        text
    )

    store = VectorStore(
        dimension=384
    )

    store.load(
        INDEX_FILE,
        METADATA_FILE
    )

    results = store.search(
        query_embedding,
        top_k=5
    )

    for i, (paper, score) in enumerate(
        results,
        start=1
    ):

        print(
            f"{i}. {paper}"
        )

        print(
            f"Similarity: {score:.2f}%"
        )

        print()


if __name__ == "__main__":

    analyze_paper(
        "papers/query.pdf"
    )