import argparse
import io
import json
import pickle
import re
import sqlite3
import sys
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

try:
    import networkx as nx
except ImportError:
    nx = None


sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

EDGE_WEIGHTS = {
    "caption_binding": 1.0,
    "same_section": 0.7,
    "cross_ref": 0.9,
}

FIGURE_ID_RE = re.compile(r"(?:figure|picture)_(\d+)", re.IGNORECASE)
TABLE_ID_RE = re.compile(r"_table_(\d+)", re.IGNORECASE)
FIGURE_REF_RE = re.compile(r"(?:figure|fig\.?|picture|图)\s*([0-9]+)", re.IGNORECASE)
TABLE_REF_RE = re.compile(r"(?:table|表)\s*([0-9]+)", re.IGNORECASE)
PAGE_ID_RE = re.compile(r"__page_(\d+)_", re.IGNORECASE)
PAGE_SPAN_RE = re.compile(r"(?:#page-|<span id=\"page-)(\d+)-\d+", re.IGNORECASE)
CAPTION_START_RE = re.compile(r"^\s*(figure|fig\.?|picture|table|图|表)\s*([0-9]+)", re.IGNORECASE)


def resolve_marker_root():
    for candidate in (Path("marker_output"), Path("data") / "marker_output"):
        if candidate.exists():
            return candidate
    return None


def load_annotations(path):
    annotation_path = Path(path)
    if not annotation_path.exists():
        print(f"提示：未找到 {annotation_path}，将仅构建自动边。")
        return {}

    payload = json.loads(annotation_path.read_text(encoding="utf-8"))
    return {
        paper: config
        for paper, config in payload.items()
        if not paper.startswith("_")
    }


def infer_source_paper(node_id, metadata):
    source_paper = metadata.get("source_paper")
    if source_paper:
        return source_paper

    for pattern in (
        r"^(.*?)_chunk_\d+$",
        r"^(.*?)_table_\d+$",
        r"^(.*?)__page_\d+_",
    ):
        match = re.match(pattern, node_id)
        if match:
            return match.group(1)
    return ""


def load_records_from_sqlite(sqlite_path, paper_filters=None):
    sqlite_file = Path(sqlite_path)
    if not sqlite_file.exists():
        raise FileNotFoundError(f"未找到数据库文件：{sqlite_file}")

    conn = sqlite3.connect(str(sqlite_file))
    cur = conn.cursor()
    rows = cur.execute(
        """
        SELECT
            c.name,
            e.id,
            e.embedding_id,
            m.key,
            m.string_value,
            m.int_value,
            m.float_value,
            m.bool_value
        FROM embeddings e
        JOIN segments s ON s.id = e.segment_id
        JOIN collections c ON c.id = s.collection
        LEFT JOIN embedding_metadata m ON m.id = e.id
        WHERE s.scope = 'METADATA'
          AND c.name IN ('text_db', 'image_db', 'table_db')
        ORDER BY c.name, e.id
        """
    )

    grouped = {}
    for collection_name, row_id, node_id, key, string_value, int_value, float_value, bool_value in rows:
        record = grouped.setdefault(
            (collection_name, row_id),
            {
                "collection": collection_name,
                "node_id": node_id,
                "metadata": {},
            },
        )
        if key is None:
            continue

        if string_value is not None:
            value = string_value
        elif int_value is not None:
            value = int_value
        elif float_value is not None:
            value = float_value
        elif bool_value is not None:
            value = bool(bool_value)
        else:
            value = None
        record["metadata"][key] = value

    conn.close()

    records = defaultdict(list)
    allowed_papers = set(paper_filters or [])
    for record in grouped.values():
        metadata = dict(record["metadata"])
        document = metadata.pop("chroma:document", "") or ""
        source_paper = infer_source_paper(record["node_id"], metadata)
        if allowed_papers and source_paper not in allowed_papers:
            continue

        records[record["collection"]].append(
            {
                "node_id": record["node_id"],
                "collection": record["collection"],
                "source_paper": source_paper,
                "document": document,
                "metadata": metadata,
            }
        )

    return records


def load_paper_context(marker_root, papers):
    paper_context = {}
    if marker_root is None:
        return paper_context

    for paper in papers:
        meta_path = marker_root / paper / f"{paper}_meta.json"
        toc_entries = []
        if meta_path.exists():
            try:
                meta_payload = json.loads(meta_path.read_text(encoding="utf-8"))
                toc_entries = sorted(
                    meta_payload.get("table_of_contents", []),
                    key=lambda item: (item.get("page_id", 10**9), item.get("title", "")),
                )
            except Exception as e:
                print(f"警告：读取 {meta_path} 失败，将跳过 TOC。{e}")

        paper_context[paper] = {
            "toc": toc_entries,
            "meta_path": str(meta_path) if meta_path.exists() else "",
        }

    return paper_context


def coerce_page_num(value):
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        match = re.search(r"\d+", value)
        if match:
            return int(match.group(0))
    return None


def infer_page_num(node_id, document, metadata):
    for key in ("page_num", "page_id", "page"):
        page_num = coerce_page_num(metadata.get(key))
        if page_num is not None:
            return page_num

    for candidate in (node_id, metadata.get("file_path", ""), document):
        if not candidate:
            continue
        match = PAGE_ID_RE.search(candidate)
        if match:
            return int(match.group(1))

    if document:
        match = PAGE_SPAN_RE.search(document)
        if match:
            return int(match.group(1))

    return None


def infer_section_path(source_paper, page_num, paper_context):
    if page_num is None:
        return None

    toc_entries = paper_context.get(source_paper, {}).get("toc", [])
    if not toc_entries:
        return None

    current_title = None
    for entry in toc_entries:
        entry_page = entry.get("page_id")
        if entry_page is None:
            continue
        if entry_page <= page_num:
            current_title = entry.get("title")
        else:
            break
    return current_title


def infer_node_type(collection_name):
    if collection_name == "image_db":
        return "figure"
    if collection_name == "table_db":
        return "table"
    return "text"


def compact_text(text, max_chars=280):
    normalized = re.sub(r"\s+", " ", (text or "")).strip()
    if len(normalized) <= max_chars:
        return normalized
    return normalized[: max_chars - 3] + "..."


def extract_caption(node_type, document, metadata):
    if node_type == "table":
        return compact_text(document, max_chars=220)

    lines = [line.strip() for line in (document or "").splitlines() if line.strip()]
    for line in lines[:8]:
        if CAPTION_START_RE.match(line):
            return compact_text(line, max_chars=220)

    if node_type == "figure":
        image_name = metadata.get("image_name")
        if image_name:
            return image_name
    return None


def build_node_index(records, paper_context):
    node_index = {}
    record_lookup = {}

    for collection_records in records.values():
        for record in collection_records:
            node_id = record["node_id"]
            source_paper = record["source_paper"]
            page_num = infer_page_num(node_id, record["document"], record["metadata"])
            node_type = infer_node_type(record["collection"])
            section_path = infer_section_path(source_paper, page_num, paper_context)
            caption = extract_caption(node_type, record["document"], record["metadata"])

            node_index[node_id] = {
                "node_id": node_id,
                "collection": record["collection"],
                "source_paper": source_paper,
                "page_num": page_num,
                "node_type": node_type,
                "section_path": section_path,
                "caption": caption,
                "document_preview": compact_text(record["document"]),
            }
            record_lookup[node_id] = record

    return node_index, record_lookup


def build_target_maps(node_index):
    targets = defaultdict(lambda: {"figure": defaultdict(list), "table": defaultdict(list)})
    for node_id, node in node_index.items():
        paper = node["source_paper"]
        caption = node.get("caption") or ""

        if node["node_type"] == "figure":
            numbers = set(FIGURE_ID_RE.findall(node_id))
            numbers.update(FIGURE_REF_RE.findall(caption))
            for number in numbers:
                targets[paper]["figure"][number].append(node_id)

        if node["node_type"] == "table":
            numbers = set(TABLE_ID_RE.findall(node_id))
            numbers.update(TABLE_REF_RE.findall(caption))
            for number in numbers:
                targets[paper]["table"][number].append(node_id)

    return targets


def has_edge_type(graph, src, dst, edge_type):
    if not graph.has_edge(src, dst):
        return False

    edge_data = graph.get_edge_data(src, dst)
    if graph.is_multigraph():
        return any(data.get("edge_type") == edge_type for data in edge_data.values())
    return edge_data.get("edge_type") == edge_type


def add_edge(graph, src, dst, edge_type, provenance, note=""):
    if src not in graph or dst not in graph or has_edge_type(graph, src, dst, edge_type):
        return False

    graph.add_edge(
        src,
        dst,
        edge_type=edge_type,
        weight=EDGE_WEIGHTS[edge_type],
        provenance=provenance,
        note=note,
    )
    return True


def chunk_sort_key(node_id):
    match = re.search(r"_chunk_(\d+)$", node_id)
    if match:
        return int(match.group(1))
    return 10**9


def connect_same_section_group(graph, group, provenance, note=""):
    existing_nodes = [node_id for node_id in group if node_id in graph]
    if len(existing_nodes) < 2:
        return 0

    existing_nodes.sort(key=chunk_sort_key)
    pairs = zip(existing_nodes, existing_nodes[1:]) if len(existing_nodes) > 8 else combinations(existing_nodes, 2)

    edge_count = 0
    for left, right in pairs:
        edge_count += int(add_edge(graph, left, right, "same_section", provenance, note))
        edge_count += int(add_edge(graph, right, left, "same_section", provenance, note))
    return edge_count


def apply_manual_annotations(graph, annotations):
    missing_nodes = []

    for paper, config in annotations.items():
        for group in config.get("same_section", []):
            connect_same_section_group(graph, group, provenance="manual", note=f"{paper}: same_section")

        for binding in config.get("caption_bindings", []):
            source = binding.get("figure_chunk") or binding.get("table_chunk")
            target = binding.get("text_chunk")
            if source not in graph or target not in graph:
                missing_nodes.append((paper, source, target, "caption_binding"))
                continue

            note = binding.get("note", "")
            add_edge(graph, source, target, "caption_binding", "manual", note)
            add_edge(graph, target, source, "caption_binding", "manual", note)

        for ref in config.get("cross_refs", []):
            source = ref.get("from")
            target = ref.get("to")
            if source not in graph or target not in graph:
                missing_nodes.append((paper, source, target, "cross_ref"))
                continue

            add_edge(graph, source, target, "cross_ref", "manual", ref.get("note", ""))

    return missing_nodes


def apply_auto_same_section_edges(graph, node_index):
    section_groups = defaultdict(list)
    for node_id, node in node_index.items():
        if node["node_type"] != "text" or not node.get("section_path"):
            continue
        section_groups[(node["source_paper"], node["section_path"])].append(node_id)

    added = 0
    for (paper, section_path), group in section_groups.items():
        added += connect_same_section_group(graph, group, provenance="auto", note=f"{paper}: {section_path}")
    return added


def apply_auto_caption_edges(graph, record_lookup, node_index, target_maps):
    added = 0
    for node_id, node in node_index.items():
        if node["node_type"] != "text":
            continue

        document = record_lookup[node_id]["document"].strip()
        match = CAPTION_START_RE.match(document)
        if not match:
            continue

        label, number = match.groups()
        paper = node["source_paper"]
        if label.lower().startswith(("figure", "fig", "picture", "图")):
            candidates = target_maps[paper]["figure"].get(number, [])
        else:
            candidates = target_maps[paper]["table"].get(number, [])

        if len(candidates) != 1:
            continue

        target_id = candidates[0]
        note = f"Auto caption binding: {label} {number}"
        added += int(add_edge(graph, target_id, node_id, "caption_binding", "auto", note))
        added += int(add_edge(graph, node_id, target_id, "caption_binding", "auto", note))
    return added


def apply_auto_cross_ref_edges(graph, record_lookup, node_index, target_maps):
    added = 0
    for node_id, node in node_index.items():
        if node["node_type"] != "text":
            continue

        document = record_lookup[node_id]["document"]
        paper = node["source_paper"]

        for number in set(FIGURE_REF_RE.findall(document)):
            candidates = target_maps[paper]["figure"].get(number, [])
            if len(candidates) == 1:
                added += int(add_edge(graph, node_id, candidates[0], "cross_ref", "auto", f"Auto cross ref: Figure {number}"))

        for number in set(TABLE_REF_RE.findall(document)):
            candidates = target_maps[paper]["table"].get(number, [])
            if len(candidates) == 1:
                added += int(add_edge(graph, node_id, candidates[0], "cross_ref", "auto", f"Auto cross ref: Table {number}"))
    return added


def summarize_graph(graph):
    edge_type_counter = Counter()
    provenance_counter = Counter()

    if graph.is_multigraph():
        for _, _, _, data in graph.edges(keys=True, data=True):
            edge_type_counter[data.get("edge_type", "unknown")] += 1
            provenance_counter[data.get("provenance", "unknown")] += 1
    else:
        for _, _, data in graph.edges(data=True):
            edge_type_counter[data.get("edge_type", "unknown")] += 1
            provenance_counter[data.get("provenance", "unknown")] += 1

    return {
        "node_count": graph.number_of_nodes(),
        "edge_count": graph.number_of_edges(),
        "edges_by_type": dict(edge_type_counter),
        "edges_by_provenance": dict(provenance_counter),
    }


def main():
    parser = argparse.ArgumentParser(description="构建跨页证据图 demo 资源。")
    parser.add_argument("--sqlite-path", default="rag_database/chroma.sqlite3")
    parser.add_argument("--annotations", default="manual_graph_annotations.json")
    parser.add_argument("--marker-root", default="")
    parser.add_argument("--graph-output", default="evidence_graph.pkl")
    parser.add_argument("--index-output", default="evidence_graph_index.json")
    parser.add_argument("--papers", nargs="*", default=None)
    args = parser.parse_args()

    if nx is None:
        print("错误：当前环境缺少 networkx，无法构建证据图。")
        sys.exit(1)

    annotations = load_annotations(args.annotations)
    annotation_papers = list(annotations.keys())
    paper_filters = args.papers or annotation_papers or None

    print("正在从 Chroma SQLite 数据库读取节点...")
    records = load_records_from_sqlite(args.sqlite_path, paper_filters=paper_filters)
    if not any(records.values()):
        print("错误：未读取到任何节点，请检查数据库路径或论文过滤条件。")
        sys.exit(1)

    available_papers = sorted({
        record["source_paper"]
        for collection_records in records.values()
        for record in collection_records
        if record["source_paper"]
    })
    marker_root = Path(args.marker_root) if args.marker_root else resolve_marker_root()
    paper_context = load_paper_context(marker_root, available_papers)

    node_index, record_lookup = build_node_index(records, paper_context)
    target_maps = build_target_maps(node_index)

    graph = nx.MultiDiGraph()
    for node_id, node in node_index.items():
        graph.add_node(node_id, **node)

    print(f"节点装载完成：{graph.number_of_nodes()} 个节点，覆盖 {len(available_papers)} 篇论文。")

    missing_nodes = apply_manual_annotations(graph, annotations)
    auto_same_section = apply_auto_same_section_edges(graph, node_index)
    auto_caption = apply_auto_caption_edges(graph, record_lookup, node_index, target_maps)
    auto_cross_ref = apply_auto_cross_ref_edges(graph, record_lookup, node_index, target_maps)

    graph_stats = summarize_graph(graph)
    output_index = {
        "_meta": {
            "papers": available_papers,
            "marker_root": str(marker_root) if marker_root else "",
            "auto_same_section_edges": auto_same_section,
            "auto_caption_edges": auto_caption,
            "auto_cross_ref_edges": auto_cross_ref,
            "missing_manual_links": missing_nodes,
            **graph_stats,
        },
        "nodes": node_index,
    }

    graph_output = Path(args.graph_output)
    index_output = Path(args.index_output)
    graph_output.parent.mkdir(parents=True, exist_ok=True)
    index_output.parent.mkdir(parents=True, exist_ok=True)

    with graph_output.open("wb") as f:
        pickle.dump(graph, f)
    index_output.write_text(
        json.dumps(output_index, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("证据图构建完成。")
    print(json.dumps(output_index["_meta"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
