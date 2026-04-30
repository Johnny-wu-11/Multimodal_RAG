import re
from collections import defaultdict


TOKEN_RE = re.compile(r"[a-z0-9]+")
HYBRID_TEXT_ROUTES = {None, "text-factual", "fixed-fusion"}


def normalize_text(text):
    return " ".join((text or "").lower().split())


def tokenize(text):
    return set(TOKEN_RE.findall((text or "").lower()))


def score_text_alignment(anchor_text, anchor_tokens, candidate_text, candidate_tokens):
    if not anchor_tokens or not candidate_tokens:
        return 0.0

    overlap = anchor_tokens & candidate_tokens
    if not overlap:
        return 0.0

    candidate_coverage = len(overlap) / len(candidate_tokens)
    anchor_coverage = len(overlap) / len(anchor_tokens)
    density = len(overlap) / max(1, min(len(candidate_tokens), 32))

    exactish = 0.0
    if candidate_text and candidate_text in anchor_text:
        exactish = 1.0
    elif anchor_text and len(candidate_text) > 120 and anchor_text in candidate_text:
        exactish = 0.55

    return (5.0 * exactish) + (3.0 * candidate_coverage) + (1.5 * anchor_coverage) + (0.5 * density)


class FixedTextAligner:
    def __init__(
        self,
        fixed_collection=None,
        structured_collection=None,
        max_matches=4,
        score_ratio=0.72,
        min_score=0.35,
        scan_batch_size=1024,
    ):
        self.fixed_collection = fixed_collection
        self.structured_collection = structured_collection
        self.max_matches = max_matches
        self.score_ratio = score_ratio
        self.min_score = min_score
        self.scan_batch_size = scan_batch_size
        self.fixed_to_structured = {}
        self.structured_to_fixed = {}
        self.available = False
        self.stats = {
            "fixed_docs": 0,
            "structured_docs": 0,
            "mapped_fixed_docs": 0,
        }
        self._build_alignment()

    def _iter_collection_rows(self, collection):
        if collection is None:
            return

        total = collection.count()
        offset = 0
        while offset < total:
            records = collection.get(
                include=["documents", "metadatas"],
                limit=self.scan_batch_size,
                offset=offset,
            )
            ids = records.get("ids", [])
            if not ids:
                break

            for doc_id, document, metadata in zip(
                records.get("ids", []),
                records.get("documents", []),
                records.get("metadatas", []),
            ):
                yield doc_id, document or "", metadata or {}

            offset += len(ids)

    def _build_alignment(self):
        if self.fixed_collection is None or self.structured_collection is None:
            return

        structured_by_paper = defaultdict(list)
        for doc_id, document, metadata in self._iter_collection_rows(self.structured_collection):
            source_paper = metadata.get("source_paper")
            if not source_paper:
                continue

            normalized = normalize_text(document)
            structured_by_paper[source_paper].append(
                {
                    "id": doc_id,
                    "normalized_text": normalized,
                    "tokens": tokenize(document),
                }
            )
            self.stats["structured_docs"] += 1

        for fixed_id, fixed_document, fixed_metadata in self._iter_collection_rows(self.fixed_collection):
            self.stats["fixed_docs"] += 1
            source_paper = fixed_metadata.get("source_paper")
            candidates = structured_by_paper.get(source_paper, [])
            if not candidates:
                continue

            fixed_normalized = normalize_text(fixed_document)
            fixed_tokens = tokenize(fixed_document)
            scored = []

            for candidate in candidates:
                score = score_text_alignment(
                    fixed_normalized,
                    fixed_tokens,
                    candidate["normalized_text"],
                    candidate["tokens"],
                )
                if score > 0:
                    scored.append((score, candidate["id"]))

            if not scored:
                continue

            scored.sort(reverse=True)
            top_score = scored[0][0]
            kept = [
                (score, doc_id)
                for score, doc_id in scored[: self.max_matches]
                if score >= max(self.min_score, top_score * self.score_ratio)
            ]
            if not kept:
                continue

            weight_sum = sum(score for score, _ in kept) or 1.0
            self.fixed_to_structured[fixed_id] = [
                {"id": doc_id, "weight": score / weight_sum}
                for score, doc_id in kept
            ]
            for score, doc_id in kept:
                self.structured_to_fixed.setdefault(doc_id, []).append(
                    {"id": fixed_id, "weight": score / weight_sum}
                )
            self.stats["mapped_fixed_docs"] += 1

        self.available = bool(self.fixed_to_structured)
        for structured_id, matches in self.structured_to_fixed.items():
            matches.sort(key=lambda item: item["weight"], reverse=True)
            self.structured_to_fixed[structured_id] = matches[:8]

    def project_fixed_hits(self, fixed_ids, rrf_k=60, score_weight=1.0):
        if not self.available:
            return {}

        mapped_scores = defaultdict(float)
        for rank, fixed_id in enumerate(fixed_ids):
            matches = self.fixed_to_structured.get(fixed_id, [])
            if not matches:
                continue

            base_score = score_weight / (rrf_k + rank + 1)
            for match in matches:
                mapped_scores[match["id"]] += base_score * match["weight"]

        return dict(mapped_scores)

    def get_fixed_aliases(self, structured_ids, max_aliases=8):
        aliases = []
        for structured_id in structured_ids:
            for match in self.structured_to_fixed.get(structured_id, [])[:max_aliases]:
                aliases.append(match["id"])
        return list(dict.fromkeys(aliases))


def infer_collection_name(doc_id):
    doc_id_lower = (doc_id or "").lower()
    if "_fixed_chunk_" in doc_id_lower:
        return "text_fixed"
    if "_table_" in doc_id_lower:
        return "table"
    if doc_id_lower.endswith((".jpeg", ".jpg", ".png")) or "__page_" in doc_id_lower:
        return "image"
    return "text"


def build_eval_alias_map(dataset, text_aligner):
    alias_map = {}
    for item in dataset:
        base_ids = list(item.get("relevant_chunks", []))
        aliases = list(base_ids)
        if (
            text_aligner is not None
            and getattr(text_aligner, "available", False)
            and item.get("expected_route") == "text-factual"
        ):
            aliases.extend(text_aligner.get_fixed_aliases(base_ids))
        alias_map[item["id"]] = list(dict.fromkeys(aliases))
    return alias_map


def build_eval_target_map(dataset, text_aligner):
    target_map = {}
    for item in dataset:
        gt_ids = list(dict.fromkeys(item.get("relevant_chunks", [])))
        alias_to_gt = {gt_id: gt_id for gt_id in gt_ids}

        if (
            text_aligner is not None
            and getattr(text_aligner, "available", False)
            and item.get("expected_route") == "text-factual"
        ):
            for gt_id in gt_ids:
                for alias_id in text_aligner.get_fixed_aliases([gt_id]):
                    alias_to_gt.setdefault(alias_id, gt_id)

        target_map[item["id"]] = {
            "gt_ids": gt_ids,
            "alias_to_gt": alias_to_gt,
        }
    return target_map


def _normalize_eval_target(eval_target):
    if isinstance(eval_target, dict) and "gt_ids" in eval_target:
        gt_ids = list(dict.fromkeys(eval_target.get("gt_ids", [])))
        alias_to_gt = dict(eval_target.get("alias_to_gt", {}))
    else:
        gt_ids = list(dict.fromkeys(eval_target or []))
        alias_to_gt = {gt_id: gt_id for gt_id in gt_ids}

    for gt_id in gt_ids:
        alias_to_gt.setdefault(gt_id, gt_id)

    return gt_ids, alias_to_gt


def match_retrieved_ids(retrieved_ids, eval_target, k=None):
    gt_ids, alias_to_gt = _normalize_eval_target(eval_target)
    matched_gt = set()
    matched_ranks = []

    upper = len(retrieved_ids) if k is None else min(len(retrieved_ids), k)
    for rank, doc_id in enumerate(retrieved_ids[:upper], start=1):
        gt_id = alias_to_gt.get(doc_id)
        if gt_id is None or gt_id in matched_gt:
            continue
        matched_gt.add(gt_id)
        matched_ranks.append(rank)

    return gt_ids, matched_gt, matched_ranks


def compute_recall_at_k(retrieved_ids, eval_target, k):
    gt_ids, matched_gt, _ = match_retrieved_ids(retrieved_ids, eval_target, k=k)
    if not gt_ids:
        return 0.0
    return len(matched_gt) / len(gt_ids)


def compute_hit_at_k(retrieved_ids, eval_target, k):
    _, matched_gt, _ = match_retrieved_ids(retrieved_ids, eval_target, k=k)
    return float(bool(matched_gt))


def compute_mrr_at_k(retrieved_ids, eval_target, k):
    _, _, matched_ranks = match_retrieved_ids(retrieved_ids, eval_target, k=k)
    return 1.0 / matched_ranks[0] if matched_ranks else 0.0


def compute_metrics(retrieved_ids, eval_target, k=None):
    gt_ids, matched_gt, matched_ranks = match_retrieved_ids(retrieved_ids, eval_target, k=k)
    if not gt_ids:
        return 0.0, 0.0, 0.0

    recall = len(matched_gt) / len(gt_ids)
    mrr = 1.0 / matched_ranks[0] if matched_ranks else 0.0
    hit_rate = 1.0 if matched_ranks else 0.0
    return recall, mrr, hit_rate


def should_use_hybrid_text(query_route):
    return query_route in HYBRID_TEXT_ROUTES
