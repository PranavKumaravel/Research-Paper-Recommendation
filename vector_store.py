import faiss
import numpy as np
import pickle


class VectorStore:

    def __init__(self, dimension):

        self.dimension = dimension

        self.index = faiss.IndexFlatL2(
            dimension
        )

        self.paper_names = []

    def add_paper(
        self,
        paper_name,
        embedding
    ):

        embedding = np.array(
            [embedding],
            dtype=np.float32
        )

        self.index.add(
            embedding
        )

        self.paper_names.append(
            paper_name
        )

    def search(
        self,
        embedding,
        top_k=5
    ):

        embedding = np.array(
            [embedding],
            dtype=np.float32
        )

        distances, indices = self.index.search(
            embedding,
            top_k
        )

        results = []

        for idx, dist in zip(
            indices[0],
            distances[0]
        ):

            if idx < len(self.paper_names):

                similarity = (
                1 / (1 + dist)
            ) * 100

            results.append(
                (
                    self.paper_names[idx],
                    similarity
                )
            )

        return results

    def save(
        self,
        index_path,
        metadata_path
    ):

        faiss.write_index(
            self.index,
            index_path
        )

        with open(
            metadata_path,
            "wb"
        ) as f:

            pickle.dump(
                self.paper_names,
                f
            )

    def load(
        self,
        index_path,
        metadata_path
    ):

        self.index = faiss.read_index(
            index_path
        )

        with open(
            metadata_path,
            "rb"
        ) as f:

            self.paper_names = pickle.load(
                f
            )