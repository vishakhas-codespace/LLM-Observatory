from langgraph.graph import StateGraph, START, END

from app.graph.state import GraphState
from app.graph.nodes import (
    understanding_node, critic_node, retrieval_node, verification_node, scoring_node,
)
from app.services.metrics import timed_node


def build_graph():
    g = StateGraph(GraphState)
    g.add_node("understanding", timed_node("understanding", understanding_node))
    g.add_node("critic", timed_node("critic", critic_node))
    g.add_node("retrieval", timed_node("retrieval", retrieval_node))
    g.add_node("verification", timed_node("verification", verification_node))
    g.add_node("scoring", timed_node("scoring", scoring_node))

    g.add_edge(START, "understanding")
    g.add_edge("understanding", "critic")      # critic and retrieval run in parallel
    g.add_edge("understanding", "retrieval")
    g.add_edge(["critic", "retrieval"], "verification")
    g.add_edge("verification", "scoring")
    g.add_edge("scoring", END)
    return g.compile()
