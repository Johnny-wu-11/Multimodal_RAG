import argparse
import json
import re
from collections import Counter
from pathlib import Path


TYPE_MAP = {
    "FACT": ("fact", "text-factual"),
    "VISUAL": ("visual", "visual-chart"),
    "TABLE": ("table", "table-lookup"),
    "CP": ("cross_page", "cross-page"),
}

CHUNK_PATTERNS = (
    (re.compile(r"^(.*?)_chunk_\d+$"), "text"),
    (re.compile(r"^(.*?)_table_\d+$"), "table"),
    (re.compile(r"^(.*?)__page_\d+_"), "image"),
)


def infer_question_family(question_id):
    prefix = question_id.split("_", 1)[0]
    if prefix not in TYPE_MAP:
        raise ValueError(f"Unsupported question prefix: {question_id}")
    question_type, expected_route = TYPE_MAP[prefix]
    return prefix, question_type, expected_route


def infer_evidence_info(relevant_chunks):
    source_papers = []
    evidence_modalities = []

    for chunk_id in relevant_chunks:
        for pattern, modality in CHUNK_PATTERNS:
            match = pattern.match(chunk_id)
            if match:
                source_papers.append(match.group(1))
                evidence_modalities.append(modality)
                break
        else:
            evidence_modalities.append("unknown")

    return sorted(set(source_papers)), sorted(set(evidence_modalities))


def main():
    parser = argparse.ArgumentParser(description="Generate a normalized evaluation set with explicit type labels.")
    parser.add_argument("--input", default="annotation_set.json")
    parser.add_argument("--output", default="annotation_set_v2.json")
    args = parser.parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)

    payload = json.loads(input_path.read_text(encoding="utf-8"))
    dataset = payload["dataset"]

    type_counter = Counter()
    route_counter = Counter()
    paper_counter = Counter()
    enriched_dataset = []

    for item in dataset:
        prefix, question_type, expected_route = infer_question_family(item["id"])
        source_papers, evidence_modalities = infer_evidence_info(item["relevant_chunks"])

        type_counter[question_type] += 1
        route_counter[expected_route] += 1
        paper_counter.update(source_papers)

        enriched = dict(item)
        enriched["question_family"] = prefix
        enriched["type"] = question_type
        enriched["expected_route"] = expected_route
        enriched["source_papers"] = source_papers
        enriched["evidence_modalities"] = evidence_modalities
        enriched_dataset.append(enriched)

    output_payload = {
        "metadata": {
            **payload.get("metadata", {}),
            "generated_by": "prepare_annotation_set_v2.py",
            "total_questions": len(enriched_dataset),
            "type_counts": dict(type_counter),
            "expected_route_counts": dict(route_counter),
            "source_paper_count": len(paper_counter),
        },
        "dataset": enriched_dataset,
    }

    output_path.write_text(
        json.dumps(output_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(f"Wrote normalized annotation set to: {output_path}")
    print(json.dumps(output_payload["metadata"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
