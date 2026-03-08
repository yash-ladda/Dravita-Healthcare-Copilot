# backend/embeddings/embed_user.py

import json
import numpy as np
import pickle
from pathlib import Path
from sentence_transformers import SentenceTransformer
import faiss  # Make sure you have faiss installed
from typing import Dict, Any, List

class UserEmbedder:
    """
    Converts user profiles and queries into vector embeddings
    """
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        print(f"🔄 Loading user embedding model: {model_name}...")
        self.model = SentenceTransformer(model_name)
        self.model_name = model_name
        print("✅ Model loaded!")
    
    def create_user_profile_text(self, user_profile: Dict[str, Any]) -> str:
        text_parts = []
        age = user_profile.get('age')
        if age: text_parts.append(f"Age: {age} years old")
        gender = user_profile.get('gender')
        if gender: text_parts.append(f"Gender: {gender}")
        conditions = user_profile.get('health_conditions', [])
        if conditions: text_parts.append(f"Health conditions: {', '.join(conditions)}")
        pre_existing = user_profile.get('pre_existing_diseases', [])
        if pre_existing: text_parts.append(f"Pre-existing diseases: {', '.join(pre_existing)}")
        coverage_needs = user_profile.get('coverage_needs', [])
        if coverage_needs: text_parts.append(f"Coverage needs: {', '.join(coverage_needs)}")
        budget = user_profile.get('budget')
        if budget: text_parts.append(f"Budget: {budget}")
        family = user_profile.get('family_members')
        if family: text_parts.append(f"Family members: {family}")
        preferences = user_profile.get('preferences', {})
        if preferences:
            pref_text = ", ".join([f"{k}: {v}" for k, v in preferences.items()])
            text_parts.append(f"Preferences: {pref_text}")
        return ". ".join(text_parts)
    
    def embed_user_profile(self, user_profile: Dict[str, Any]) -> Dict[str, Any]:
        profile_text = self.create_user_profile_text(user_profile)
        embedding = self.model.encode(profile_text, convert_to_numpy=True)
        return {
            "user_profile": user_profile,
            "profile_text": profile_text,
            "embedding": embedding,
            "embedding_model": self.model_name
        }

def create_sample_user_profile():
    return {
        "age": 35,
        "gender": "male",
        "health_conditions": ["diabetes", "hypertension"],
        "pre_existing_diseases": ["type 2 diabetes"],
        "coverage_needs": ["hospitalization", "cancer coverage", "day care treatment"],
        "budget": "10000-15000 per year",
        "family_members": 4,
        "preferences": {
            "cashless_facility": True,
            "network_hospitals": "prefer large network",
            "claim_settlement": "quick settlement preferred"
        }
    }

# -----------------------------
# Main Script
# -----------------------------
if __name__ == "__main__":
    embedder = UserEmbedder()
    sample_profile = create_sample_user_profile()
    
    # Embed user
    embedded_user = embedder.embed_user_profile(sample_profile)
    
    # Save user embedding
    output_path = Path("outputs/user_embedding.pkl")
    with open(output_path, "wb") as f:
        pickle.dump(embedded_user, f)
    print(f"💾 User embedding saved → {output_path}")

    # -----------------------------
    # Load policy index and metadata
    # -----------------------------
    faiss_index_path = Path("outputs/policy_index.faiss")
    metadata_path = Path("outputs/policy_metadata.pkl")
    
    if faiss_index_path.exists() and metadata_path.exists():
        index = faiss.read_index(str(faiss_index_path))
        with open(metadata_path, "rb") as f:
            policy_metadata = pickle.load(f)
        
        # Search top 3 policies
        user_vector = embedded_user['embedding'].reshape(1, -1).astype('float32')
        distances, indices = index.search(user_vector, k=3)
        
        print("\n🔍 Top 3 recommended policies for user:")
        for rank, (idx, dist) in enumerate(zip(indices[0], distances[0]), start=1):
            policy = policy_metadata[idx]
            print({
                "rank": rank,
                "policy_name": policy["policy_name"],
                "provider": policy["provider"],   # <-- updated key
                "type": policy["type"],           # <-- updated key
                "distance": dist
            })
    else:
        print("⚠️ Policy index or metadata not found. Skipping recommendation.")
