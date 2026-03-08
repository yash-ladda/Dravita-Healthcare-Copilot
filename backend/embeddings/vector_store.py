# backend/embeddings/vector_store.py

import faiss
import numpy as np
import pickle
from pathlib import Path
from typing import List, Dict, Any


class PolicyVectorStore:
    """
    Handles storage and similarity search for policy embeddings using FAISS.
    """

    def __init__(self, embedding_dim: int = 384):
        """
        Initialize FAISS index.
        Args:
            embedding_dim: Dimension of the embedding vectors (e.g., 384 for MiniLM)
        """
        self.embedding_dim = embedding_dim
        self.index = faiss.IndexFlatL2(embedding_dim)  # L2 distance index
        self.metadata = []  # store policy info alongside vectors
        print(f"✅ Initialized FAISS index with dimension {embedding_dim}")

    def add_embeddings(self, embedded_policies: List[Dict[str, Any]]):
        """
        Add embeddings (from pickle) into FAISS index
        """
        all_vectors = []
        for policy in embedded_policies:
            # Add full embedding
            all_vectors.append(policy["full_embedding"])
            self.metadata.append({
                "policy_name": policy["policy_metadata"].get("policy_name"),
                "provider": policy["policy_metadata"].get("provider_name"),
                "type": policy["policy_metadata"].get("policy_type")
            })
        
        # Convert to NumPy array and add to index
        vectors = np.array(all_vectors).astype("float32")
        self.index.add(vectors)
        print(f"📥 Added {len(vectors)} embeddings to FAISS index")

    def search(self, query_vector: np.ndarray, top_k: int = 5) -> List[Dict[str, Any]]:
        """
        Search for top_k most similar policies
        """
        query_vector = np.array([query_vector]).astype("float32")
        distances, indices = self.index.search(query_vector, top_k)
        
        results = []
        for i, idx in enumerate(indices[0]):
            if idx < len(self.metadata):
                results.append({
                    "rank": i + 1,
                    "policy_name": self.metadata[idx]["policy_name"],
                    "provider": self.metadata[idx]["provider"],
                    "type": self.metadata[idx]["type"],
                    "distance": float(distances[0][i])
                })
        return results

    def save_index(self, index_path: str, metadata_path: str):
        """
        Save FAISS index and metadata
        """
        faiss.write_index(self.index, index_path)
        with open(metadata_path, "wb") as f:
            pickle.dump(self.metadata, f)
        print(f"💾 Saved FAISS index → {index_path}")
        print(f"💾 Saved metadata → {metadata_path}")

    def load_index(self, index_path: str, metadata_path: str):
        """
        Load FAISS index and metadata from disk
        """
        self.index = faiss.read_index(index_path)
        with open(metadata_path, "rb") as f:
            self.metadata = pickle.load(f)
        print(f"📂 Loaded FAISS index and metadata successfully!")


# ------------------------------------
# Convenience function for setup
# ------------------------------------
def build_vector_store(embedding_pkl: str, index_path: str, metadata_path: str):
    """
    Build a FAISS index from saved policy embeddings
    """
    with open(embedding_pkl, "rb") as f:
        embedded_policies = pickle.load(f)
    
    # Get dimension (e.g., 384)
    dim = embedded_policies[0]["full_embedding"].shape[0]
    store = PolicyVectorStore(embedding_dim=dim)
    store.add_embeddings(embedded_policies)
    
    # Save index
    store.save_index(index_path, metadata_path)
    return store


if __name__ == "__main__":
    # Example usage
    # embedding_pkl = "outputs/policy_embeddings.pkl"
    embedding_pkl = "outputs/all_policy_embeddings.pkl"
    index_path = "outputs/policy_index.faiss"
    metadata_path = "outputs/policy_metadata.pkl"

    if Path(embedding_pkl).exists():
        print("⚙️ Building vector store from embeddings...")
        store = build_vector_store(embedding_pkl, index_path, metadata_path)

        # Example: query test (using first policy)
        query_vec = store.index.reconstruct(0)
        results = store.search(query_vec, top_k=3)
        print("\n🔍 Similar Policies:")
        for r in results:
            print(r)
