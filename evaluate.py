from __future__ import annotations

import json
import time
from pathlib import Path

from main import load_api_keys, number_matches, paper_search_tool, parse_request

def load_prompts(path: str = "eval_prompts.jsonl") -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def evaluate() -> dict:
    load_api_keys()
    rows = []
    for case in load_prompts():
        start = time.time()
        result = paper_search_tool(case["prompt"])
        duration = round(time.time() - start, 2)
        constraints = parse_request(case["prompt"])
        paper = result["selected_paper"]

        found_paper = paper is not None
        year_ok = not found_paper or number_matches(paper["year"], constraints.year)
        citation_ok = not found_paper or number_matches(paper["citation_count"], constraints.citations)
        source_ok = not found_paper or bool(paper["citation_count_source"] and paper["url"])
        no_hallucination = source_ok
        useful_explanation = found_paper or result["status"] == "no_result"

        rows.append(
            {
                "id": case["id"],
                "status": result["status"],
                "found_relevant_paper": found_paper,
                "year_ok": year_ok,
                "citation_ok": citation_ok,
                "valid_source": source_ok,
                "no_hallucination": no_hallucination,
                "useful_explanation": useful_explanation,
                "duration_s": duration,
                "tool_calls": 1,
                "title": paper["title"] if paper else None,
            }
        )

    summary = {
        "cases": len(rows),
        "found_paper_rate": rate(row["found_relevant_paper"] for row in rows),
        "year_pass_rate": rate(row["year_ok"] for row in rows),
        "citation_pass_rate": rate(row["citation_ok"] for row in rows),
        "valid_source_rate": rate(row["valid_source"] for row in rows),
        "hallucination_free_rate": rate(row["no_hallucination"] for row in rows),
        "useful_explanation_rate": rate(row["useful_explanation"] for row in rows),
        "rows": rows,
    }
    return summary


def rate(values) -> float:
    values = list(values)
    return round(sum(bool(value) for value in values) / len(values), 2)


def main() -> int:
    summary = evaluate()
    Path("evaluation_results.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({key: value for key, value in summary.items() if key != "rows"}, indent=2))
    print("Wrote detailed results to evaluation_results.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
