from flask import Flask, request, jsonify
from flask_cors import CORS
from pathlib import Path
import pickle
import os
import json

from embeddings.embed_user import UserEmbedder
from embeddings.vector_store import PolicyVectorStore
from knowledge_graph.query_parser import parse_user_query
from knowledge_graph.build_graph import build_query_graph
from knowledge_graph.judge import generate_explanations

from utils.llm_helper import generate_llm_reply

from knowledge_graph.build_graph import summarize_graph

app = Flask(__name__)
CORS(app)

INDEX_PATH = Path("embeddings/outputs/policy_index.faiss")
META_PATH = Path("embeddings/outputs/policy_metadata.pkl")

store = PolicyVectorStore(embedding_dim=384)
if INDEX_PATH.exists() and META_PATH.exists():
    store.load_index(str(INDEX_PATH), str(META_PATH))
    with open(META_PATH, "rb") as f:
        POLICY_META = pickle.load(f)
    print(f"✅ Loaded {len(POLICY_META)} policies successfully!")
else:
    POLICY_META = []
    print("⚠️ Missing FAISS index or metadata! Run embed_policies.py first.")


@app.route("/chat", methods=["POST"])
def chat_response():
    data = request.json or {}
    user_message = data.get("message", "").strip().lower()
    if not user_message:
        return jsonify({"error": "Message required"}), 400

    # === 1. Handle greetings directly ===
    greetings = ["hi", "hello", "hey", "good morning", "good evening"]
    if user_message in greetings:
        return jsonify({
            "reply": "Hello! How can I help you today in finding the right health insurance plan?",
            "entities": {},
            "recommendations": [],
            "graph_summary": {}
        })

    # === 2. Process full insurance-related query ===
    entities = parse_user_query(user_message)
    embedder = UserEmbedder()
    user_emb = embedder.model.encode(user_message, convert_to_numpy=True)

    # Search for top matching policies
    results = store.search(user_emb, top_k=3)

    # Build knowledge graph
    G = build_query_graph(entities, results)
    graph_summary_text = summarize_graph(G)

    # Generate explanations (rule-based)
    explanations = generate_explanations(entities, results)

    context_data = {
        "entities": entities,
        "graph_summary": graph_summary_text,
        "explanations": explanations
    }

    # Generate professional LLM-based reply
    reply = generate_llm_reply(user_message, results, context=context_data)

    return jsonify({
        "reply": reply.strip(),
        "entities": entities,
        "recommendations": results,
        "graph_summary": {
            "nodes": len(G.nodes), "edges": len(G.edges), "summary":graph_summary_text
            }
    })


if __name__ == "__main__":
    app.run(debug=True)
