import json
import pickle
import re
from collections import defaultdict, deque
from pathlib import Path

from text_hybrid_support import should_use_hybrid_text

try:
    import networkx as nx
except ImportError:
    nx = None


GRAPH_ROUTE_TYPE = "cross-page"
FIGURE_REF_RE = re.compile(r"(?:figure|fig\.?|picture|图)\s*([0-9]+)", re.IGNORECASE)
TABLE_REF_RE = re.compile(r"(?:table|表)\s*([0-9]+)", re.IGNORECASE)


def get_keyword_bonus(query, doc_id):
    query_lower = query.lower()
    doc_id_lower = doc_id.lower()
    bonus = 0.0

    for number in FIGURE_REF_RE.findall(query_lower):
        if f"figure_{number}" in doc_id_lower or f"picture_{number}" in doc_id_lower:
            bonus += 2.0

    for number in TABLE_REF_RE.findall(query_lower):
        if f"table_{number}" in doc_id_lower:
            bonus += 2.0

    return bonus


def normalize_scores(score_map):
    if not score_map:
        return {}

    max_score = max(score_map.values())
    if max_score <= 0:
        return {doc_id: 0.0 for doc_id in score_map}

    return {doc_id: score / max_score for doc_id, score in score_map.items()}


def query_collection_ids(collection, q_vec, n_results):
    if collection is None or n_results <= 0:
        return []

    try:
        results = collection.query(query_embeddings=[q_vec], n_results=n_results)
        return results.get("ids", [[]])[0]
    except Exception:
        return []


def vector_rrf_search(
    query,
    q_vec,
    route_config,
    collections,
    query_route=None,
    fetch_k=None,
    rrf_k=60,
    keyword_bonus_fn=None,
):
    raw_results = {}
    rrf_scores = defaultdict(float)
    text_aligner = collections.get("_text_aligner")
    use_hybrid_text = (
        text_aligner is not None
        and getattr(text_aligner, "available", False)
        and collections.get("text_fixed") is not None
        and should_use_hybrid_text(query_route)
    )

    for modality in ("text", "table", "image"):
        n_results = fetch_k if fetch_k is not None else route_config.get(modality, 0)
        if n_results <= 0:
            continue

        ids = query_collection_ids(collections.get(modality), q_vec, n_results)
        raw_results[modality] = ids
        for rank, doc_id in enumerate(ids):
            score = 1.0 / (rrf_k + rank + 1)
            if keyword_bonus_fn and query_route in {"visual-chart", "table-lookup", "cross-page"}:
                score += keyword_bonus_fn(query, doc_id)
            rrf_scores[doc_id] += score

        if modality == "text" and use_hybrid_text:
            fixed_ids = query_collection_ids(
                collections.get("text_fixed"),
                q_vec,
                route_config.get("text_fixed", n_results),
            )
            raw_results["text_fixed"] = fixed_ids
            fixed_weight = 1.35 if query_route == "text-factual" else 1.0
            for rank, doc_id in enumerate(fixed_ids):
                rrf_scores[doc_id] += fixed_weight / (rrf_k + rank + 1)
            projected_weight = 0.45 if query_route == "text-factual" else 0.30
            for doc_id, score in text_aligner.project_fixed_hits(
                fixed_ids,
                rrf_k=rrf_k,
                score_weight=projected_weight,
            ).items():
                rrf_scores[doc_id] += score

    sorted_docs = sorted(rrf_scores.items(), key=lambda item: item[1], reverse=True)
    return {
        "raw_results": raw_results,
        "scores": dict(rrf_scores),
        "sorted_docs": sorted_docs,
        "sorted_ids": [doc_id for doc_id, _ in sorted_docs],
    }


class EvidenceGraphRetriever:
    def __init__(
        self,
        graph_path="evidence_graph.pkl",
        index_path="evidence_graph_index.json",
        alpha=0.6,
        beta=0.4,
        seed_count=10,
        vector_candidate_count=20,
        expansion_hops=1,
        enabled_edge_types=None,
    ):
        self.graph_path = Path(graph_path)
        self.index_path = Path(index_path)
        self.alpha = alpha
        self.beta = beta
        self.seed_count = seed_count
        self.vector_candidate_count = vector_candidate_count
        self.expansion_hops = expansion_hops
        self.enabled_edge_types = set(enabled_edge_types) if enabled_edge_types else None
        self.graph = None
        self.node_index = {}
        self.available = False
        self.load_assets()

    def load_assets(self):
        self.available = False
        self.graph = None
        self.node_index = {}

        if nx is None:
            return
        if not self.graph_path.exists() or not self.index_path.exists():
            return

        try:
            with self.graph_path.open("rb") as f:
                self.graph = pickle.load(f)
            index_payload = json.loads(self.index_path.read_text(encoding="utf-8"))
            self.node_index = index_payload.get("nodes", index_payload)
            self.available = True
        except Exception as e:
            print(f"警告：证据图资源加载失败，将退回纯向量检索。{e}")

    def describe_node(self, node_id):
        return self.node_index.get(node_id, {})

    def _iter_edges(self, node_id, allowed_edge_types=None):
        if not self.available or self.graph is None or not self.graph.has_node(node_id):
            return []

        allowed = allowed_edge_types or self.enabled_edge_types
        neighbors = []

        if self.graph.is_multigraph():
            for _, dst, _, data in self.graph.out_edges(node_id, keys=True, data=True):
                edge_type = data.get("edge_type")
                if allowed and edge_type not in allowed:
                    continue
                neighbors.append((dst, float(data.get("weight", 0.0)), edge_type))

            for src, _, _, data in self.graph.in_edges(node_id, keys=True, data=True):
                edge_type = data.get("edge_type")
                if allowed and edge_type not in allowed:
                    continue
                neighbors.append((src, float(data.get("weight", 0.0)), edge_type))
        else:
            for _, dst, data in self.graph.out_edges(node_id, data=True):
                edge_type = data.get("edge_type")
                if allowed and edge_type not in allowed:
                    continue
                neighbors.append((dst, float(data.get("weight", 0.0)), edge_type))

            for src, _, data in self.graph.in_edges(node_id, data=True):
                edge_type = data.get("edge_type")
                if allowed and edge_type not in allowed:
                    continue
                neighbors.append((src, float(data.get("weight", 0.0)), edge_type))

        return neighbors

    def _expand_graph(self, seed_ids, expansion_hops=None, seed_count=None, allowed_edge_types=None):
        graph_scores = defaultdict(float)
        graph_trace = defaultdict(list)
        max_hops = expansion_hops or self.expansion_hops
        max_seeds = seed_count or self.seed_count

        for seed_rank, seed_id in enumerate(seed_ids[:max_seeds], start=1):
            initial_bonus = 1.0 / seed_rank
            queue = deque([(seed_id, initial_bonus, 0, frozenset({seed_id}))])

            while queue:
                current_id, current_bonus, depth, visited = queue.popleft()
                if depth >= max_hops:
                    continue

                for neighbor_id, edge_weight, edge_type in self._iter_edges(
                    current_id,
                    allowed_edge_types=allowed_edge_types,
                ):
                    if neighbor_id == seed_id:
                        continue

                    contribution = edge_weight * current_bonus
                    if depth > 0:
                        contribution /= (depth + 1)

                    graph_scores[neighbor_id] += contribution
                    graph_trace[neighbor_id].append(
                        {
                            "seed": seed_id,
                            "from": current_id,
                            "depth": depth + 1,
                            "edge_type": edge_type,
                            "contribution": round(contribution, 6),
                        }
                    )

                    if depth + 1 < max_hops and neighbor_id not in visited:
                        queue.append(
                            (
                                neighbor_id,
                                contribution,
                                depth + 1,
                                visited | {neighbor_id},
                            )
                        )

        return dict(graph_scores), dict(graph_trace)

    def retrieve(
        self,
        query,
        q_type,
        q_vec,
        collections,
        route_config,
        top_k=10,
        fetch_k=None,
        rrf_k=60,
        alpha=None,
        beta=None,
        vector_bundle=None,
        keyword_bonus_fn=get_keyword_bonus,
        expansion_hops=None,
        allowed_edge_types=None,
    ):
        alpha = self.alpha if alpha is None else alpha
        beta = self.beta if beta is None else beta

        vector_bundle = vector_bundle or vector_rrf_search(
            query=query,
            q_vec=q_vec,
            route_config=route_config,
            collections=collections,
            query_route=q_type,
            fetch_k=fetch_k,
            rrf_k=rrf_k,
            keyword_bonus_fn=keyword_bonus_fn,
        )

        vector_sorted_ids = vector_bundle["sorted_ids"]
        vector_scores = vector_bundle["scores"]

        if q_type != GRAPH_ROUTE_TYPE or not self.available:
            return {
                "top_ids": vector_sorted_ids[:top_k],
                "final_scores": dict(vector_bundle["sorted_docs"][:top_k]),
                "vector_bundle": vector_bundle,
                "graph_scores": {},
                "graph_trace": {},
                "graph_used": False,
                "graph_available": self.available,
            }

        graph_scores, graph_trace = self._expand_graph(
            seed_ids=vector_sorted_ids,
            expansion_hops=expansion_hops,
            seed_count=self.seed_count,
            allowed_edge_types=allowed_edge_types,
        )

        vector_pool_ids = vector_sorted_ids[: self.vector_candidate_count]
        vector_pool_scores = {
            doc_id: vector_scores.get(doc_id, 0.0)
            for doc_id in vector_pool_ids
        }
        vector_norm = normalize_scores(vector_pool_scores)
        graph_norm = normalize_scores(graph_scores)

        candidate_ids = list(dict.fromkeys(vector_pool_ids + list(graph_scores.keys())))
        final_scores = {}
        for doc_id in candidate_ids:
            final_scores[doc_id] = (
                alpha * vector_norm.get(doc_id, 0.0)
                + beta * graph_norm.get(doc_id, 0.0)
            )

        final_sorted = sorted(final_scores.items(), key=lambda item: item[1], reverse=True)
        return {
            "top_ids": [doc_id for doc_id, _ in final_sorted[:top_k]],
            "final_scores": dict(final_sorted[:top_k]),
            "vector_bundle": vector_bundle,
            "graph_scores": graph_scores,
            "graph_trace": graph_trace,
            "graph_used": bool(graph_scores),
            "graph_available": self.available,
        }
