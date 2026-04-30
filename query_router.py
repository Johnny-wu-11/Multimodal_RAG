import json
import os
import re

try:
    from openai import AzureOpenAI
except ImportError:
    AzureOpenAI = None


ENDPOINT = os.getenv(
    "AZURE_OPENAI_ENDPOINT",
    "https://jiaxi-mcsi3q1s-eastus2.cognitiveservices.azure.com/",
)
API_KEY = os.getenv("AZURE_OPENAI_API_KEY", "apikey").strip()
DEPLOYMENT = os.getenv("AZURE_OPENAI_DEPLOYMENT", "gpt-5.2-chat")
API_VERSION = os.getenv("AZURE_OPENAI_API_VERSION", "2024-12-01-preview")

ROUTE_LABELS = ("text-factual", "visual-chart", "table-lookup", "cross-page")
FIXED_FUSION_ROUTE = "fixed-fusion"

TEXTUAL_FACT_RE = re.compile(
    r"\b(what|which|who|when|where|why|how|is|are|does|do|can|could|specific|factor|"
    r"feature|effect|mechanism|definition|purpose|role|duration|type|mean|used to|used for)\b"
)


def build_client():
    if AzureOpenAI is None:
        return None
    if not API_KEY or API_KEY.lower() == "apikey":
        return None

    return AzureOpenAI(
        api_version=API_VERSION,
        azure_endpoint=ENDPOINT,
        api_key=API_KEY,
    )


client = build_client()


def rule_classify(query: str):
    """Rule-first routing with a stronger text-factual default."""
    q = query.lower()

    if re.search(
        r"cross|across|section.+table|figure.+section|跨页|综合|结合正文|"
        r"relate|compare|relationship|align|correlate|联系|关联",
        q,
    ):
        return "cross-page", 0.95

    if re.search(r"table|表|fps|accuracy|score|ap\b|bleu|performance|多少|对比", q):
        return "table-lookup", 0.90

    if re.search(r"figure|fig\.|picture|图\s*\d|chart|graph|trend|show in|visualization", q):
        return "visual-chart", 0.90

    if TEXTUAL_FACT_RE.search(q):
        return "text-factual", 0.85

    return "text-factual", 0.70


def llm_classify(query: str):
    """LLM fallback classifier. Returns fixed fusion if the client is unavailable."""
    if client is None:
        return FIXED_FUSION_ROUTE, 0.0

    prompt = f"""You are a query router for an academic multimodal RAG system.
Classify the user question into exactly one label:
- text-factual
- visual-chart
- table-lookup
- cross-page

Return JSON only in the format:
{{"label":"one label above","confidence":0.0}}

Question: {query}
"""
    try:
        response = client.chat.completions.create(
            model=DEPLOYMENT,
            messages=[{"role": "user", "content": prompt}],
        )
        raw = response.choices[0].message.content.strip()
        parsed = json.loads(raw)
        label = parsed.get("label", "").strip()
        confidence = float(parsed.get("confidence", 0.0))
        if label in ROUTE_LABELS:
            return label, max(0.0, min(confidence, 1.0))
    except Exception as exc:
        print(f"Warning: LLM routing failed, falling back to fixed fusion. {exc}")

    return FIXED_FUSION_ROUTE, 0.0


def route_query(query: str, fallback_threshold: float = 0.75):
    """Rule-first routing with optional LLM refinement and true fixed-fusion fallback."""
    rule_type, rule_conf = rule_classify(query)
    if rule_conf >= fallback_threshold:
        return {
            "route": rule_type,
            "confidence": rule_conf,
            "source": "rule",
            "used_fallback": False,
        }

    llm_type, llm_conf = llm_classify(query)
    if llm_type in ROUTE_LABELS and llm_conf >= fallback_threshold:
        return {
            "route": llm_type,
            "confidence": llm_conf,
            "source": "llm",
            "used_fallback": False,
        }

    return {
        "route": FIXED_FUSION_ROUTE,
        "confidence": max(rule_conf, llm_conf),
        "source": "fallback",
        "used_fallback": True,
        "rule_suggestion": rule_type,
        "llm_suggestion": llm_type if llm_type in ROUTE_LABELS else "",
    }


def get_query_route(query: str, fallback_threshold: float = 0.75):
    return route_query(query, fallback_threshold=fallback_threshold)["route"]


RELAXED_ROUTING_TABLE = {
    "text-factual": {"text": 80, "text_fixed": 80, "image": 0, "table": 0},
    "visual-chart": {"text": 50, "image": 60, "table": 0},
    "table-lookup": {"text": 40, "image": 0, "table": 60},
    "cross-page": {"text": 60, "image": 60, "table": 60},
    FIXED_FUSION_ROUTE: {"text": 80, "text_fixed": 80, "image": 60, "table": 60},
}
