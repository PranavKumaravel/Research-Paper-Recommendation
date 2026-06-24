import os

from pdf_parser import extract_text
from embeddings import PaperEmbedder
from vector_store import VectorStore


PAPERS_FOLDER = "papers"

INDEX_FILE = (
    "faiss_index/papers.index"
)

METADATA_FILE = (
    "faiss_index/papers.pkl"
)


def build_database():

    embedder = PaperEmbedder()

    store = VectorStore(
        dimension=384
    )

    pdf_files = [

        f for f in os.listdir(
            PAPERS_FOLDER
        )

        if f.endswith(".pdf")
    ]

    print(
        f"Found {len(pdf_files)} papers"
    )

    for pdf_file in pdf_files:

        pdf_path = os.path.join(
            PAPERS_FOLDER,
            pdf_file
        )

        print(
            f"Processing: {pdf_file}"
        )

        try:

            text = extract_text(
                pdf_path
            )

            text = text[:5000]

            embedding = (
                embedder.embed(
                    text
                )
            )

            store.add_paper(
                pdf_file,
                embedding
            )

        except Exception as e:

            print(
                f"Failed: {pdf_file}"
            )

            print(e)

    store.save(
        INDEX_FILE,
        METADATA_FILE
    )

    print(
        "\nDatabase Built Successfully"
    )


if __name__ == "__main__":

    build_database()