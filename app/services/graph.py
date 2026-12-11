import json
import os
import networkx as nx
from google import genai
from google.genai import types
from app.core.config import settings

GRAPH_FILE_PATH = "knowledge_graph.gml"

# --- Load existing graph from disk or create new one ---
def load_graph_from_disk():
    if os.path.exists(GRAPH_FILE_PATH):
        try:
            return nx.read_gml(GRAPH_FILE_PATH)
        except Exception as e:
            print(f"[GRAPH] Could not load graph file, initializing new one: {e}")
    return nx.DiGraph()

def save_graph_to_disk():
    global kg_graph
    try:
        nx.write_gml(kg_graph, GRAPH_FILE_PATH)
        print(f"[GRAPH] Successfully saved graph with {kg_graph.number_of_nodes()} nodes.")
    except Exception as e:
        print(f"[GRAPH ERROR] Failed to persist graph to disk: {e}")

kg_graph = load_graph_from_disk()
client = genai.Client(api_key=settings.GEMINI_API_KEY)


def extract_entities_and_relations(text_chunk: str):
    """Uses Gemini to extract structured Entity-Relation-Entity triples from a text chunk."""
    
    prompt = f"""
    You are an expert Knowledge Graph engineer. Extract key entities and relationships from the text below.
    
    Return a JSON array of objects representing triples with keys: "source", "relation", "target".
    
    Example:
    [
      {{"source": "Marketing", "relation": "INCLUDES", "target": "Digital Marketing"}},
      {{"source": "Digital Marketing", "relation": "USES", "target": "Social Media Ads"}}
    ]

    Text Chunk:
    {text_chunk}
    """

    try:
        response = client.models.generate_content(
            model="gemini-3.8-flash",  # <--- UPDATED MODEL NAME HERE
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json"
            )
        )
        
        triples = json.loads(response.text)
        return triples
    except Exception as e:
        print(f"[ERROR] Failed to extract graph triples: {e}")
        return []


def add_triples_to_graph(triples):
    """Adds extracted triples into NetworkX and saves to disk."""
    global kg_graph
    added_count = 0
    for item in triples:
        source = item.get("source")
        relation = item.get("relation")
        target = item.get("target")

        if source and target and relation:
            kg_graph.add_node(source)
            kg_graph.add_node(target)
            kg_graph.add_edge(source, target, relation=relation)
            added_count += 1

    if added_count > 0:
        save_graph_to_disk()


def query_graph_context(entities: list):
    """Queries the Knowledge Graph for sub-graphs related to the identified entities."""
    global kg_graph
    graph_facts = []

    for entity in entities:
        if len(entity) < 3: # Skip short words
            continue
        for node in kg_graph.nodes():
            if entity.lower() in str(node).lower():
                for target in kg_graph.successors(node):
                    edge_data = kg_graph.get_edge_data(node, target)
                    rel = edge_data.get("relation", "RELATED_TO")
                    graph_facts.append(f"({node}) - [{rel}] -> ({target})")

    return graph_facts


def get_graph_data():
    """Exports nodes and edges from kg_graph for UI visualization."""
    global kg_graph
    # Reload from disk so web workers always fetch updated data
    kg_graph = load_graph_from_disk()
    nodes = [{"id": str(node), "label": str(node)} for node in kg_graph.nodes()]
    edges = [
        {
            "from": str(u),
            "to": str(v),
            "label": str(data.get("relation", "RELATED_TO"))
        }
        for u, v, data in kg_graph.edges(data=True)
    ]
    return {"nodes": nodes, "edges": edges}