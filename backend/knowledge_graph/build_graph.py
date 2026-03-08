import os
import json
import networkx as nx
from pathlib import Path

def build_query_graph(entities, results):
    """
    Build a small knowledge graph for the current user query.
    Connects query entities (like age, condition, coverage)
    to the top matched policies and their providers.
    """
    G = nx.Graph()

    # Add main query node
    G.add_node("User_Query", type="query")

    # Add entities (like age, gender, conditions)
    for category, values in entities.items():
        if not values:
            continue
        for val in values:
            # ✅ Fix: Convert dicts or complex values to readable strings
            if isinstance(val, dict):
                val_str = ", ".join(f"{k}: {v}" for k, v in val.items())
            else:
                val_str = str(val)

            G.add_node(val_str, type=category)
            G.add_edge("User_Query", val_str, relation="mentions")

    # Add retrieved policies and providers
    for policy in results:
        policy_name = policy.get("policy_name", "Unknown Policy")
        provider = policy.get("provider", "Unknown Provider")
        policy_type = policy.get("type", "N/A")

        G.add_node(policy_name, type="policy")
        G.add_edge("User_Query", policy_name, relation="relevant_to")

        if provider:
            G.add_node(provider, type="provider")
            G.add_edge(policy_name, provider, relation="provided_by")

        if policy_type != "N/A":
            G.add_node(policy_type, type="policy_type")
            G.add_edge(policy_name, policy_type, relation="belongs_to")

    return G

def build_knowledge_graph(metadata_dir, output_path):
    G = nx.DiGraph()

    # Load each metadata JSON file
    for file in os.listdir(metadata_dir):
        if file.endswith(".json"):
            path = os.path.join(metadata_dir, file)
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            
            policy_name = data.get("policy_name", "Unknown Policy")
            provider = data.get("provider", "Unknown Provider")
            coverage = data.get("coverage", [])
            age = data.get("age_limit", "N/A")

            # Add nodes
            G.add_node(policy_name, type="policy")
            G.add_node(provider, type="provider")

            # Add relationships
            G.add_edge(policy_name, provider, relation="provided_by")

            if coverage:
                for item in coverage:
                    G.add_node(item, type="coverage")
                    G.add_edge(policy_name, item, relation="covers")

            if age != "N/A":
                G.add_node(str(age), type="age_limit")
                G.add_edge(policy_name, str(age), relation="eligible_for")

    nx.write_gexf(G, output_path)
    print(f"✅ Knowledge Graph saved to {output_path}")
    print(f"📊 Total Nodes: {len(G.nodes())}, Edges: {len(G.edges())}")

def summarize_graph(G):
    """
    Summarize the knowledge graph into a human-readable text.
    This will help the LLM understand relationships between user query, entities, and policies.
    """
    summary_lines = []

    for node, data in G.nodes(data=True):
        node_type = data.get("type", "")
        if node_type == "query":
            continue  # skip main query node

        connected_nodes = list(G.neighbors(node))
        if connected_nodes:
            summary_lines.append(
                f"{node_type.capitalize()} '{node}' is linked to: {', '.join(connected_nodes)}"
            )

    if not summary_lines:
        return "No significant relationships were found for this query."

    return "\n".join(summary_lines)


if __name__ == "__main__":
    base_dir = Path(__file__).parent
    metadata_dir = base_dir.parent / "metadata_extraction" / "outputs" / "metadata"
    output_file = base_dir / "graph_builder" / "outputs" / "policy_graph.gexf"
    output_file.parent.mkdir(parents=True, exist_ok=True)

    build_knowledge_graph(metadata_dir, output_file)
