"""Graph backends with one shared interface: NetworkX (default) and Neo4j."""
from __future__ import annotations

from typing import Protocol

import networkx as nx

from ..config import settings


class GraphStore(Protocol):
    def load(self, g: dict) -> None: ...
    def nodes(self) -> list[dict]: ...
    def neighborhood(self, node_ids: list[str], hops: int = 1, limit: int = 200) -> list[dict]: ...


def _edge_view(nodes: dict, e: dict) -> dict:
    return {**e, "source_name": nodes[e["source"]]["name"], "source_type": nodes[e["source"]]["type"],
            "target_name": nodes[e["target"]]["name"], "target_type": nodes[e["target"]]["type"]}


class NetworkXStore:
    def __init__(self) -> None:
        self.g = nx.MultiDiGraph()

    def load(self, g: dict) -> None:
        self.g.clear()
        for n in g["nodes"]:
            self.g.add_node(n["id"], **n)
        for e in g["edges"]:
            self.g.add_edge(e["source"], e["target"], **e)

    def nodes(self) -> list[dict]:
        return [d for _, d in self.g.nodes(data=True)]

    def neighborhood(self, node_ids: list[str], hops: int = 1, limit: int = 200) -> list[dict]:
        nodes = dict(self.g.nodes(data=True))
        frontier, seen_nodes, out, seen_edges = set(node_ids), set(node_ids), [], set()
        for _ in range(hops):
            nxt = set()
            for nid in sorted(frontier):  # sorted: deterministic order across runs
                if nid not in self.g:
                    continue
                for u, v, k, d in list(self.g.out_edges(nid, keys=True, data=True)) + \
                                  list(self.g.in_edges(nid, keys=True, data=True)):
                    if (u, v, k) in seen_edges:
                        continue
                    seen_edges.add((u, v, k))
                    out.append(_edge_view(nodes, d))
                    other = v if u == nid else u
                    # Only expand further through Condition nodes: going
                    # Drug -> every condition using it -> all their edges explodes.
                    if other not in seen_nodes and nodes[other]["type"] == "Condition":
                        nxt.add(other)
                    seen_nodes.add(other)
                    if len(out) >= limit:
                        return out
            frontier = nxt
        return out


class Neo4jStore:
    """Same interface backed by Neo4j (e.g. AuraDB Free). Node label = entity type."""

    def __init__(self) -> None:
        from neo4j import GraphDatabase
        if not settings.neo4j_uri or not settings.neo4j_password:
            raise SystemExit("Set NEO4J_URI / NEO4J_USER / NEO4J_PASSWORD in .env to use the neo4j backend.")
        self.driver = GraphDatabase.driver(settings.neo4j_uri, auth=(settings.neo4j_user, settings.neo4j_password))

    def load(self, g: dict) -> None:
        with self.driver.session() as s:
            s.run("MATCH (n:Entity) DETACH DELETE n")
            s.run("CREATE CONSTRAINT entity_id IF NOT EXISTS FOR (n:Entity) REQUIRE n.id IS UNIQUE")
            by_type: dict[str, list] = {}
            for n in g["nodes"]:
                by_type.setdefault(n["type"], []).append(n)
            for t, rows in by_type.items():  # labels can't be parameterised; t comes from a fixed Literal
                s.run(f"UNWIND $rows AS r MERGE (n:Entity:{t} {{id: r.id}}) "
                      "SET n.name = r.name, n.type = r.type, n.aliases = r.aliases, n.docs = r.docs", rows=rows)
            by_rel: dict[str, list] = {}
            for e in g["edges"]:
                by_rel.setdefault(e["relation"], []).append(e)
            for rel, rows in by_rel.items():
                s.run(f"UNWIND $rows AS r MATCH (a:Entity {{id: r.source}}), (b:Entity {{id: r.target}}) "
                      f"CREATE (a)-[x:{rel}]->(b) SET x += r",
                      rows=[{k: v for k, v in e.items() if v is not None} for e in rows])

    def nodes(self) -> list[dict]:
        with self.driver.session() as s:
            return [dict(r["n"]) for r in s.run("MATCH (n:Entity) RETURN n")]

    def neighborhood(self, node_ids: list[str], hops: int = 1, limit: int = 200) -> list[dict]:
        q = (
            "MATCH (a:Entity)-[r]-(b:Entity) WHERE a.id IN $ids "
            "WITH DISTINCT r LIMIT $limit "
            "MATCH (s)-[r]->(t) RETURN r, s, t"
        )
        out = []
        with self.driver.session() as s:
            for rec in s.run(q, ids=node_ids, limit=limit):
                e = dict(rec["r"])
                e.update(relation=rec["r"].type,
                         source_name=rec["s"]["name"], source_type=rec["s"]["type"],
                         target_name=rec["t"]["name"], target_type=rec["t"]["type"])
                out.append(e)
        if hops > 1:
            conds = {e["source"] for e in out if e["source_type"] == "Condition"} - set(node_ids)
            if conds:
                out += self.neighborhood(sorted(conds), hops=1, limit=limit - len(out))
        return out


def get_store(backend: str | None = None) -> GraphStore:
    backend = (backend or settings.graph_backend).lower()
    if backend == "neo4j":
        return Neo4jStore()
    return NetworkXStore()
