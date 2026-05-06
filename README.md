# Research Scout Agent

AutoGen school project for finding research papers with external tools. The agent parses a user request, searches Semantic Scholar, filters by year and citation constraints in Python, and returns a short evidence-based recommendation.

## Quick Start

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item secrets\api_keys.env.example secrets\api_keys.env
```

Edit `secrets\api_keys.env`:

```text
MISTRAL_API_KEY=your-key
MISTRAL_MODEL=open-mistral-nemo
SEMANTIC_SCHOLAR_API_KEY=your-key
```

`MISTRAL_API_KEY` is required for the AutoGen agent mode. `SEMANTIC_SCHOLAR_API_KEY` is optional; Semantic Scholar can be used without a key, but a key improves rate limits.

## Run

AutoGen + Mistral:

```powershell
python main.py "Find a paper about retrieval-augmented generation published before 2021 with more than 500 citations."
```

Cheap tool-only mode for demos and debugging:

```powershell
python main.py --tool-only "Find a paper about retrieval-augmented generation published before 2021 with more than 500 citations."
```

JSON view:

```powershell
python main.py --tool-only --json "Find a research paper about LLM agents for software engineering that was published after 2022 and has at least 100 citations."
```

## Files

- `main.py`: parser, custom paper-search tool, deterministic filtering, AutoGen setup.
- `evaluate.py`: runs the evaluation prompts.
- `eval_prompts.jsonl`: 12 evaluation prompts.
- `evaluation_results.json`: latest evaluation output.
- `tests/test_research_scout.py`: simple unit tests.
- `requirements.txt`: exact course dependencies.
- `secrets/api_keys.env.example`: safe template for local API keys.

## Workflow

1. The user asks for a paper.
2. `parse_request()` extracts the topic plus year and citation constraints.
3. AutoGen calls `paper_search_tool()`.
4. The tool searches Semantic Scholar.
5. Python code filters candidates by publication year and citation count.
6. Python code rejects weak topic matches.
7. AutoGen explains the selected tool result, or rejects the request if no result passed.

Deterministic code handles parsing, search parameters, hard filtering, and citation verification. The LLM is used for the final natural-language answer and is instructed to use only tool-returned metadata.

Returned answers include:

- paper title
- authors
- publication year
- citation count
- citation count source
- link to the paper page
- short explanation of why the paper matches the request

## Evaluation

Run:

```powershell
python evaluate.py
```

The evaluation checks:

- found a paper or correctly rejected the prompt
- respected year constraints
- respected citation constraints
- provided a valid citation-count source and link when a paper was returned
- avoided hallucinated metadata
- gave a useful explanation or no-result reason

References used for the evaluation design:

- AgentBench: Evaluating LLMs as Agents, https://arxiv.org/abs/2308.03688
- RAGAS: Automated Evaluation of Retrieval Augmented Generation, https://arxiv.org/abs/2309.15217

For no-result cases, year/citation/source checks count as passed because the agent did not return unsupported metadata.

Latest local run:

- Cases: 12
- Found paper rate: 0.67
- Year pass rate: 1.0
- Citation pass rate: 1.0
- Valid source rate: 1.0
- Hallucination-free rate: 1.0
- Useful explanation rate: 1.0

## Reflection

What worked well: Semantic Scholar returns the fields needed for this assignment: title, authors, year, citation count, URL, and abstract. Keeping the year and citation checks in Python made the results easier to trust than asking the LLM to decide everything.

What failed or was unreliable: Narrow prompts sometimes returned no result, and very ambiguous prompts can retrieve papers outside the intended software/AI domain. A safe rejection is still better than returning a paper that violates the constraints.

Tool calls: The evaluation uses one custom paper-search tool call per prompt.

Hallucination prevention: The LLM only sees tool output. Citation counts are copied from Semantic Scholar, and hard constraints are checked by Python before the final answer is generated.

With more time, I would improve topic parsing, add a second source such as OpenAlex for citation cross-checking, and make relevance scoring more domain-aware.