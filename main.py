from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path

import requests
from dotenv import load_dotenv


def load_api_keys() -> None:

    load_dotenv()
    load_dotenv(Path("secrets") / "api_keys.env", override=True)


def suppress_demo_noise() -> None:
    warnings.filterwarnings(
        "ignore",
        message=r"flaml\.automl is not available.*",
        category=UserWarning,
    )
    warnings.filterwarnings(
        "ignore",
        message=r"Cost calculation is not implemented.*",
        category=UserWarning,
    )


@dataclass
class NumberConstraint:
    operator: str
    value: int
    tolerance: int | None = None


@dataclass
class SearchRequest:
    topic: str
    year: NumberConstraint | None = None
    citations: NumberConstraint | None = None
    prefer_recent: bool = False


@dataclass
class Paper:
    title: str
    authors: list[str]
    year: int | None
    citation_count: int | None
    citation_count_source: str
    url: str | None
    abstract: str | None
    paper_id: str
    hard_constraints_passed: bool = False


# The parser below is intentionally simple. It does not ask the LLM to
# understand constraints. It looks for a few known phrases and turns them into
# NumberConstraint objects.
#
# Operator names:
# - lt means less than
# - lte means less than or equal
# - gt means greater than
# - gte means greater than or equal
# - eq means equal
# - approx means approximately equal
YEAR_PATTERNS: list[tuple[str, str]] = [
    (r"\b(?:after|newer than|later than)\s+((?:19|20)\d{2})\b", "gt"),
    (r"\b(?:since|from)\s+((?:19|20)\d{2})\b", "gte"),
    (r"\b(?:before|older than|earlier than)\s+((?:19|20)\d{2})\b", "lt"),
    (r"\b(?:in|published in)\s+((?:19|20)\d{2})\b", "eq"),
]

CITATION_PATTERNS: list[tuple[str, str]] = [
    (r"\b(?:at least|minimum|min\.?|>=)\s+([\d,]+)\s+(?:citations?|cites?)\b", "gte"),
    (r"\b(?:more than|over|above|>)\s+([\d,]+)\s+(?:citations?|cites?)\b", "gt"),
    (r"\b(?:at most|maximum|max\.?|<=)\s+([\d,]+)\s+(?:citations?|cites?)\b", "lte"),
    (r"\b(?:less than|under|below|<)\s+([\d,]+)\s+(?:citations?|cites?)\b", "lt"),
    (r"\b(?:around|about|approximately|approx\.?)\s+([\d,]+)\s+(?:citations?|cites?)\b", "approx"),
]

RECENT_WORDS = ["recent", "latest", "new", "very recent"]

TOPIC_WORDS_TO_REMOVE = [
    "find",
    "a",
    "an",
    "paper",
    "papers",
    "research",
    "article",
    "articles",
    "for",
    "about",
    "on",
    "that",
    "was",
    "published",
    "with",
    "and",
    "has",
    "have",
    "explain",
    "summarize",
    "contribution",
    "why",
    "it",
    "is",
    "relevant",
    "recent",
    "very",
    "classic",
    "source",
    "citation count",
    "citation",
    "citations",
]

TOPIC_PATTERNS_TO_REMOVE = [
    r"\bin\s+5\s*-\s*7\s+sentences\b",
    r"\b(?:before|after|since|from|in|at least|more than|at most|less than|around|about|over|under|minimum|maximum|min\.?|max\.?|approx\.?|approximately)\s+[\d,]+\b",
    r"(?:>=|>|<=|<)\s+[\d,]+\b",
    r"\b[\d,]+\s+(?:citations?|cites?)\b",
]


def build_llm_config() -> dict:
    return {
        "config_list": [
            {
                "model": os.getenv("MISTRAL_MODEL", "open-mistral-nemo"),
                "api_key": os.getenv("MISTRAL_API_KEY", ""),
                "api_type": "mistral",
                "api_rate_limit": 0.25,
                "repeat_penalty": 1.1,
                "temperature": 0.0,
                "seed": 42,
                "stream": False,
                "native_tool_calls": False,
                "cache_seed": None,
            }
        ]
    }


def parse_request(user_request: str) -> SearchRequest:
    """Turn the user's sentence into a simple SearchRequest object."""
    text = user_request.lower()

    return SearchRequest(
        topic=clean_topic(user_request),
        year=parse_year_constraint(text),
        citations=parse_citation_constraint(text),
        prefer_recent=mentions_recent_paper(text),
    )


def parse_year_constraint(text: str) -> NumberConstraint | None:
    for pattern, operator in YEAR_PATTERNS:
        match = re.search(pattern, text)
        if match:
            year = int(match.group(1))
            return NumberConstraint(operator, year)
    return None


def parse_citation_constraint(text: str) -> NumberConstraint | None:
    for pattern, operator in CITATION_PATTERNS:
        match = re.search(pattern, text)
        if match:
            citation_count = int(match.group(1).replace(",", ""))
            tolerance = None
            if operator == "approx":
                tolerance = max(5, int(citation_count * 0.1))
            return NumberConstraint(operator, citation_count, tolerance)
    return None


def mentions_recent_paper(text: str) -> bool:
    for word in RECENT_WORDS:
        if has_whole_word_or_phrase(text, word):
            return True
    return False


def clean_topic(user_request: str) -> str:
    text = user_request.lower()

    for pattern in TOPIC_PATTERNS_TO_REMOVE:
        text = re.sub(pattern, " ", text)

    for word_or_phrase in TOPIC_WORDS_TO_REMOVE:
        text = remove_whole_word_or_phrase(text, word_or_phrase)

    text = re.sub(r"[^a-z0-9+\- ]+", " ", text)
    return re.sub(r"\s+", " ", text).strip() or user_request.strip()


def has_whole_word_or_phrase(text: str, word_or_phrase: str) -> bool:
    pattern = whole_word_or_phrase_pattern(word_or_phrase)
    return bool(re.search(pattern, text))


def remove_whole_word_or_phrase(text: str, word_or_phrase: str) -> str:
    pattern = whole_word_or_phrase_pattern(word_or_phrase)
    return re.sub(pattern, " ", text)


def whole_word_or_phrase_pattern(word_or_phrase: str) -> str:
    escaped = re.escape(word_or_phrase)
    escaped = escaped.replace(r"\ ", r"\s+")
    return rf"\b{escaped}\b"


def paper_search_tool(user_request: str, limit: int = 10) -> dict:
    """External tool: searches Semantic Scholar and verifies constraints."""
    parsed = parse_request(user_request)
    provider_errors = []

    try:
        raw_candidates = search_semantic_scholar(parsed, limit=max(limit * 2, 10))
        provider = "Semantic Scholar"
    except Exception as exc:
        provider_errors.append(f"Semantic Scholar failed: {type(exc).__name__}: {exc}")
        return {
            "request": user_request,
            "parsed_constraints": request_to_dict(parsed),
            "selected_paper": None,
            "candidate_count": 0,
            "passed_hard_constraints": 0,
            "relevant_after_filtering": 0,
            "provider_used": None,
            "provider_errors": provider_errors,
            "status": "error",
            "reason": "Semantic Scholar failed.",
        }

    passed = []
    for paper in raw_candidates:
        if passes_constraints(paper, parsed):
            passed.append(paper)

    relevant = []
    for paper in passed:
        if is_relevant_enough(paper, parsed.topic):
            relevant.append(paper)

    ranked = sorted(relevant, key=lambda paper: relevance_score(paper, parsed.topic), reverse=True)

    selected = ranked[0] if ranked else None
    return {
        "request": user_request,
        "parsed_constraints": request_to_dict(parsed),
        "selected_paper": paper_to_dict(selected) if selected else None,
        "candidate_count": len(raw_candidates),
        "passed_hard_constraints": len(passed),
        "relevant_after_filtering": len(relevant),
        "provider_used": provider,
        "provider_errors": provider_errors,
        "status": "ok" if selected else "no_result",
        "reason": None
        if selected
        else "No provider result satisfied the year/citation constraints and basic relevance check.",
    }


def search_semantic_scholar(parsed: SearchRequest, limit: int = 10) -> list[Paper]:
    api_key = os.getenv("SEMANTIC_SCHOLAR_API_KEY")
    params = {
        "query": parsed.topic,
        "limit": min(max(limit, 1), 100),
        "fields": "paperId,title,authors,year,citationCount,url,abstract,externalIds",
        "year": year_parameter(parsed.year),
        "minCitationCount": minimum_citation_parameter(parsed.citations),
        "sort": "publicationDate:desc" if parsed.prefer_recent else None,
    }
    params = remove_empty_parameters(params)
    headers = {"User-Agent": "research-scout-school-project/1.0"}
    if api_key:
        headers["x-api-key"] = api_key

    url = "https://api.semanticscholar.org/graph/v1/paper/search"
    payload = get_json_with_cache(url, params=params, headers=headers)

    papers = []
    for item in payload.get("data", []):
        papers.append(paper_from_semantic_scholar(item))
    return papers


def remove_empty_parameters(params: dict) -> dict:
    cleaned = {}
    for key, value in params.items():
        if value is not None:
            cleaned[key] = value
    return cleaned


def get_json_with_cache(url: str, params: dict, headers: dict) -> dict:
    cache_path = cache_path_for_request(url, params)

    if cache_path.exists():
        return json.loads(cache_path.read_text(encoding="utf-8"))

    payload = get_json_from_api(url, params, headers)
    cache_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def cache_path_for_request(url: str, params: dict) -> Path:
    cache_dir = Path(".cache")
    cache_dir.mkdir(exist_ok=True)

    cache_data = {"url": url, "params": params}
    cache_text = json.dumps(cache_data, sort_keys=True)
    cache_key = hashlib.sha256(cache_text.encode("utf-8")).hexdigest()
    return cache_dir / f"{cache_key}.json"


def get_json_from_api(url: str, params: dict, headers: dict) -> dict:
    last_error: Exception | None = None

    for attempt in range(4):
        try:
            response = requests.get(url, params=params, headers=headers, timeout=20)
            if response.status_code == 429 and attempt < 3:
                time.sleep(2**attempt)
                continue
            response.raise_for_status()
            return response.json()
        except requests.RequestException as exc:
            last_error = exc
            if attempt < 3:
                time.sleep(2**attempt)
                continue
            raise
    raise RuntimeError(f"Request failed: {last_error}")


def paper_from_semantic_scholar(item: dict) -> Paper:
    return Paper(
        title=item.get("title") or "",
        authors=semantic_scholar_authors(item),
        year=item.get("year"),
        citation_count=item.get("citationCount"),
        citation_count_source="Semantic Scholar citationCount",
        url=item.get("url"),
        abstract=item.get("abstract"),
        paper_id=item.get("paperId") or "",
    )


def semantic_scholar_authors(item: dict) -> list[str]:
    authors = []
    for author in item.get("authors", []):
        name = author.get("name")
        if name:
            authors.append(name)
    return authors


def year_parameter(year: NumberConstraint | None) -> str | None:
    if year is None:
        return None
    if year.operator == "eq":
        return str(year.value)
    if year.operator == "gt":
        return f"{year.value + 1}-"
    if year.operator == "gte":
        return f"{year.value}-"
    if year.operator == "lt":
        return f"-{year.value - 1}"
    if year.operator == "lte":
        return f"-{year.value}"
    return None


def minimum_citation_parameter(citations: NumberConstraint | None) -> int | None:
    if citations is None:
        return None
    if citations.operator == "gt":
        return citations.value + 1
    if citations.operator == "gte":
        return citations.value
    return None


def passes_constraints(paper: Paper, parsed: SearchRequest) -> bool:
    year_matches = number_matches(paper.year, parsed.year)
    citations_match = number_matches(paper.citation_count, parsed.citations)

    paper.hard_constraints_passed = year_matches and citations_match
    return paper.hard_constraints_passed


def number_matches(value: int | None, constraint: NumberConstraint | None) -> bool:
    if constraint is None:
        return True
    if value is None:
        return False
    if constraint.operator == "lt":
        return value < constraint.value
    if constraint.operator == "lte":
        return value <= constraint.value
    if constraint.operator == "gt":
        return value > constraint.value
    if constraint.operator == "gte":
        return value >= constraint.value
    if constraint.operator == "eq":
        return value == constraint.value
    if constraint.operator == "approx":
        tolerance = constraint.tolerance or max(5, int(constraint.value * 0.1))
        return abs(value - constraint.value) <= tolerance
    return False


def relevance_score(paper: Paper, topic: str) -> int:
    topic_words = important_words(topic)
    paper_text = combined_paper_text(paper)

    score = 0
    for word in topic_words:
        if word in paper_text:
            score += 1

    if topic.lower() in paper.title.lower():
        score += 5

    if paper.citation_count:
        score += min(paper.citation_count // 1000, 3)

    return score


def is_relevant_enough(paper: Paper, topic: str) -> bool:
    topic_words = important_words(topic)
    if not topic_words:
        return True

    title = paper.title.lower()
    abstract = (paper.abstract or "").lower()
    paper_text = f"{title} {abstract}"
    topic_phrase = " ".join(topic.lower().split())
    title_words = all_words(title)
    abstract_words = all_words(abstract)

    matching_title_words = topic_words & title_words
    matching_abstract_words = topic_words & abstract_words

    if topic_phrase and topic_phrase in paper_text:
        return True

    if len(topic_words) >= 3:
        enough_words_in_title = len(matching_title_words) >= 2
        one_title_word_and_rest_in_abstract = (
            len(matching_title_words) >= 1 and len(matching_abstract_words) >= len(topic_words) - 1
        )
        return enough_words_in_title or one_title_word_and_rest_in_abstract

    if len(topic_words) == 2:
        return topic_phrase in paper_text

    return bool(matching_title_words or matching_abstract_words)


def combined_paper_text(paper: Paper) -> str:
    return f"{paper.title} {paper.abstract or ''}".lower()


def important_words(text: str) -> set[str]:
    words = set()
    for word in all_words(text):
        if len(word) > 2:
            words.add(word)
    return words


def all_words(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def request_to_dict(parsed: SearchRequest) -> dict:
    return {
        "topic": parsed.topic,
        "year": asdict(parsed.year) if parsed.year else None,
        "citations": asdict(parsed.citations) if parsed.citations else None,
        "prefer_recent": parsed.prefer_recent,
    }


def paper_to_dict(paper: Paper | None) -> dict | None:
    if paper is None:
        return None
    data = asdict(paper)
    data["paper_page"] = paper.url
    return data


def format_tool_result(result: dict) -> str:
    paper = result["selected_paper"]
    if not paper:
        return f"No suitable paper found.\nReason: {result['reason']}\nConstraints: {result['parsed_constraints']}"

    authors = ", ".join(paper["authors"][:6])
    if len(paper["authors"]) > 6:
        authors += ", et al."
    return "\n".join(
        [
            f"Title: {paper['title']}",
            f"Authors: {authors or 'Unknown'}",
            f"Publication year: {paper['year']}",
            f"Citation count: {paper['citation_count']}",
            f"Citation count source: {paper['citation_count_source']}",
            f"Link: {paper['url']}",
            "",
            "Why it matches:",
            (
                f"The paper was returned by {result['provider_used']} for the requested topic. "
                "Its year and citation count were checked by deterministic Python code, "
                "not guessed by the LLM."
            ),
        ]
    )


def run_autogen_agent(user_request: str) -> None:
    """Run the small AutoGen two-agent setup."""
    if not os.getenv("MISTRAL_API_KEY"):
        raise RuntimeError("MISTRAL_API_KEY is missing. Add it to secrets/api_keys.env or run with --tool-only.")

    from autogen import AssistantAgent, UserProxyAgent, register_function

    def search_current_user_request() -> dict:
        """Search using the exact original request, so the LLM cannot rewrite constraints."""
        return paper_search_tool(user_request)

    assistant = AssistantAgent(
        name="research_scout",
        llm_config=build_llm_config(),
        system_message=(
            "You are Research Scout, an AI research assistant. "
            "Always use the paper_search_tool before answering. "
            "Only use citation counts, years, authors, and links returned by the tool. "
            "If selected_paper is null, answer exactly: "
            "'No suitable paper found. Reason: <reason from tool>. TERMINATE' "
            "and do not add any other sentence. "
            "Return title, authors, year, citation count, citation source, link, and a short explanation. "
            "If the user asks for a specific explanation length, follow that length. "
            "Do not ask follow-up questions. Every final answer must end with the exact word TERMINATE."
        ),
    )
    tool_runner = UserProxyAgent(
        name="tool_runner",
        human_input_mode="NEVER",
        llm_config=False,
        code_execution_config={"use_docker": False},
        is_termination_msg=lambda msg: "TERMINATE" in (msg.get("content") or ""),
    )

    register_function(
        search_current_user_request,
        caller=assistant,
        executor=tool_runner,
        name="paper_search_tool",
        description="Search Semantic Scholar using the exact original user request and return one paper that satisfies topic, year, and citation constraints.",
    )

    chat_result = tool_runner.initiate_chat(
        assistant,
        silent=True,
        message=(
            "Use the paper_search_tool to answer this request. "
            "If the tool returns selected_paper=null, do not ask a follow-up question. "
            f"User request: {user_request}"
        ),
    )
    print(chat_result.summary)


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    suppress_demo_noise()
    load_api_keys()
    parser = argparse.ArgumentParser(description="Research Scout Agent")
    parser.add_argument("request", nargs="*", help="Research paper request")
    parser.add_argument("--tool-only", action="store_true", help="Skip AutoGen and show the deterministic tool result")
    parser.add_argument("--json", action="store_true", help="Print JSON from the tool")
    args = parser.parse_args()

    user_request = " ".join(args.request).strip()
    if not user_request:
        parser.error("Please provide a research paper request.")

    if args.tool_only or args.json:
        result = paper_search_tool(user_request)
        if args.json:
            print(json.dumps(result, indent=2, ensure_ascii=False))
        else:
            print(format_tool_result(result))
        return 0

    try:
        run_autogen_agent(user_request)
    except RuntimeError as exc:
        print(f"Could not run AutoGen agent: {exc}")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
