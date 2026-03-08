# backend/embeddings/embed_policies.py

import json
import numpy as np
from pathlib import Path
from sentence_transformers import SentenceTransformer
from typing import List, Dict, Any
import pickle

class PolicyEmbedder:
    """
    Converts insurance policy metadata into vector embeddings
    """
    
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        """
        Initialize embedder with a sentence transformer model
        
        Args:
            model_name: HuggingFace model name
                - "all-MiniLM-L6-v2" (384 dims, fast, good quality) [RECOMMENDED]
                - "all-mpnet-base-v2" (768 dims, slower, better quality)
                - "paraphrase-multilingual-MiniLM-L12-v2" (384 dims, multilingual)
        """
        print(f"🔄 Loading embedding model: {model_name}...")
        self.model = SentenceTransformer(model_name)
        self.model_name = model_name
        print(f"✅ Model loaded! Embedding dimension: {self.model.get_sentence_embedding_dimension()}")
    
    def create_policy_text(self, metadata: Dict[str, Any]) -> str:
        """
        Convert policy metadata into a comprehensive text representation
        """
        text_parts = []
        
        # Policy name and type
        if metadata.get('policy_name'):
            text_parts.append(f"Policy: {metadata['policy_name']}")
        
        if metadata.get('policy_type'):
            text_parts.append(f"Type: {metadata['policy_type']}")
        
        if metadata.get('provider_name'):
            text_parts.append(f"Provider: {metadata['provider_name']}")
        
        # Coverage details
        coverage = metadata.get('coverage_details', [])
        if coverage:
            text_parts.append("\nCoverage:")
            for benefit in coverage:
                benefit_name = benefit.get('benefit_name', '')
                description = benefit.get('description', '')
                text_parts.append(f"- {benefit_name}: {description}")
        
        # Exclusions
        exclusions = metadata.get('exclusions', [])
        if exclusions:
            text_parts.append("\nExclusions:")
            for exc in exclusions[:10]:  # Limit to top 10
                category = exc.get('category', '')
                desc = exc.get('description', '')
                text_parts.append(f"- Not covered: {category} - {desc}")
        
        # Sum insured
        if metadata.get('sum_insured'):
            text_parts.append(f"\nSum Insured: {metadata['sum_insured']}")
        
        # Waiting periods
        waiting = metadata.get('waiting_periods', [])
        if waiting:
            text_parts.append("\nWaiting Periods:")
            for wp in waiting:
                text_parts.append(f"- {wp.get('type', '')}: {wp.get('duration', '')}")
        
        return "\n".join(text_parts)
    
    def create_chunk_texts(self, metadata: Dict[str, Any]) -> List[Dict[str, str]]:
        """
        Create multiple text chunks for better semantic search
        Each chunk focuses on a specific aspect
        """
        chunks = []
        
        # Chunk 1: Overview
        overview = f"{metadata.get('policy_name', '')} - {metadata.get('policy_type', '')} by {metadata.get('provider_name', '')}"
        chunks.append({
            "type": "overview",
            "text": overview,
            "metadata": {
                "policy_name": metadata.get('policy_name'),
                "provider": metadata.get('provider_name')
            }
        })
        
        # Chunk 2: Each coverage benefit
        coverage = metadata.get('coverage_details', [])
        for benefit in coverage:
            benefit_text = f"Coverage: {benefit.get('benefit_name', '')}. {benefit.get('description', '')} Conditions: {benefit.get('conditions', '')}"
            chunks.append({
                "type": "coverage",
                "text": benefit_text,
                "metadata": {
                    "benefit_name": benefit.get('benefit_name'),
                    "policy_name": metadata.get('policy_name')
                }
            })
        
        # Chunk 3: Exclusions (grouped)
        exclusions = metadata.get('exclusions', [])
        if exclusions:
            exclusion_texts = [f"{exc.get('category', '')}: {exc.get('description', '')}" 
                              for exc in exclusions[:15]]
            exclusion_chunk = "Exclusions and what is not covered: " + ". ".join(exclusion_texts)
            chunks.append({
                "type": "exclusions",
                "text": exclusion_chunk,
                "metadata": {
                    "policy_name": metadata.get('policy_name')
                }
            })
        
        # Chunk 4: Claim process
        claim_process = metadata.get('claim_process', {})
        if claim_process:
            intimation = claim_process.get('intimation', {})
            docs = claim_process.get('documents_required', [])
            claim_text = f"Claim Process: Timeline: {intimation.get('timeline', '')}. Required documents: {', '.join(docs[:5])}"
            chunks.append({
                "type": "claims",
                "text": claim_text,
                "metadata": {
                    "policy_name": metadata.get('policy_name')
                }
            })
        
        return chunks
    
    def embed_policy(self, metadata: Dict[str, Any]) -> Dict[str, Any]:
        """
        Create embeddings for a single policy
        Returns both full policy embedding and chunk embeddings
        """
        # Full policy embedding
        full_text = self.create_policy_text(metadata)
        full_embedding = self.model.encode(full_text, convert_to_numpy=True)
        
        # Chunk embeddings
        chunks = self.create_chunk_texts(metadata)
        chunk_embeddings = []
        
        for chunk in chunks:
            embedding = self.model.encode(chunk['text'], convert_to_numpy=True)
            chunk_embeddings.append({
                "type": chunk['type'],
                "text": chunk['text'],
                "embedding": embedding,
                "metadata": chunk['metadata']
            })
        
        return {
            "policy_metadata": metadata,
            "full_embedding": full_embedding,
            "full_text": full_text,
            "chunks": chunk_embeddings,
            "embedding_model": self.model_name
        }
    
    def embed_policies_batch(self, metadata_list: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Embed multiple policies
        """
        print(f"\n🔄 Embedding {len(metadata_list)} policies...")
        
        embedded_policies = []
        for i, metadata in enumerate(metadata_list, 1):
            print(f"   Processing {i}/{len(metadata_list)}: {metadata.get('policy_name', 'Unknown')}")
            embedded = self.embed_policy(metadata)
            embedded_policies.append(embedded)
        
        print(f"✅ Embedded {len(embedded_policies)} policies successfully!")
        return embedded_policies
    
    def save_embeddings(self, embedded_policies: List[Dict[str, Any]], output_path: str):
        """
        Save embeddings to disk
        """
        output_file = Path(output_path)
        output_file.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_file, 'wb') as f:
            pickle.dump(embedded_policies, f)
        
        print(f"💾 Embeddings saved to: {output_path}")
    
    def load_embeddings(self, input_path: str) -> List[Dict[str, Any]]:
        """
        Load embeddings from disk
        """
        with open(input_path, 'rb') as f:
            embedded_policies = pickle.load(f)
        
        print(f"📂 Loaded {len(embedded_policies)} embedded policies")
        return embedded_policies


# ------------------------------------
#  Convenience Functions
# ------------------------------------
def embed_metadata_file(metadata_path: str, output_path: str, model_name: str = "all-MiniLM-L6-v2"):
    """
    Embed a single metadata JSON file
    """
    # Load metadata
    with open(metadata_path, 'r', encoding='utf-8') as f:
        metadata = json.load(f)
    
    # Create embedder
    embedder = PolicyEmbedder(model_name=model_name)
    
    # Embed
    embedded = embedder.embed_policy(metadata)
    
    # Save
    embedder.save_embeddings([embedded], output_path)
    
    return embedded


def embed_metadata_directory(metadata_dir: str, output_path: str, model_name: str = "all-MiniLM-L6-v2"):
    """
    Embed all metadata JSON files in a directory
    """
    metadata_dir = Path(metadata_dir)
    metadata_files = list(metadata_dir.glob("*.json"))
    
    print(f"📂 Found {len(metadata_files)} metadata files")
    
    # Load all metadata
    metadata_list = []
    for file in metadata_files:
        try:
            with open(file, 'r', encoding='utf-8') as f:
                metadata = json.load(f)
                metadata_list.append(metadata)
        except Exception as e:
            print(f"⚠️ Error loading {file.name}: {e}")
    
    # Create embedder
    embedder = PolicyEmbedder(model_name=model_name)
    
    # Embed all
    embedded_policies = embedder.embed_policies_batch(metadata_list)
    
    # Save
    embedder.save_embeddings(embedded_policies, output_path)
    
    return embedded_policies


# ------------------------------------
#  Main Script
# ------------------------------------
if __name__ == "__main__":
    # Example usage
    
    # Option 1: Embed single file
    # metadata_file = "../metadata_extraction/outputs/metadata/sample_cleaned_metadata.json"
    # output_file = "outputs/policy_embeddings.pkl"
    
    # if Path(metadata_file).exists():
    #     print("="*60)
    #     print("EMBEDDING SINGLE POLICY")
    #     print("="*60)
    #     embed_metadata_file(metadata_file, output_file)
    
    # Option 2: Embed entire directory
    metadata_dir = "../metadata_extraction/outputs/metadata"
    output_file = "outputs/all_policy_embeddings.pkl"
    embed_metadata_directory(metadata_dir, output_file)