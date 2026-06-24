from embeddings import PaperEmbedder
from vector_store import VectorStore


embedder = PaperEmbedder()

store = VectorStore(
    dimension=384
)

papers = [

    (
        "Transformer Paper",
        """
        Attention mechanisms and
        transformer architectures
        for NLP.
        """
    ),

    (
        "Autonomous Driving",
        """
        Self driving cars,
        perception systems,
        planning and control.
        """
    ),

    (
        "Reinforcement Learning",
        """
        Q learning,
        policy gradients,
        deep reinforcement learning.
        """
    )
]

for name, text in papers:

    embedding = embedder.embed(
        text
    )

    store.add_paper(
        name,
        embedding
    )

query = """
Transformer models
for language understanding
"""

query_embedding = embedder.embed(
    query
)

results = store.search(
    query_embedding,
    top_k=3
)

print("\nMost Similar Papers:\n")

for paper, score in results:

    print(
        f"{paper} | Distance={score:.3f}"
    )