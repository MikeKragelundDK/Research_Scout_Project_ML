import unittest

from main import NumberConstraint, Paper, is_relevant_enough, number_matches, parse_request, passes_constraints


class ResearchScoutTests(unittest.TestCase):
    def test_parse_year_and_citation_constraints(self):
        parsed = parse_request(
            "Find a paper about retrieval-augmented generation published before 2021 with more than 500 citations."
        )
        self.assertEqual(parsed.topic, "retrieval-augmented generation")
        self.assertEqual(parsed.year.operator, "lt")
        self.assertEqual(parsed.year.value, 2021)
        self.assertEqual(parsed.citations.operator, "gt")
        self.assertEqual(parsed.citations.value, 500)

    def test_parse_approximate_citations(self):
        parsed = parse_request("Find a paper about tool agents with around 100 citations.")
        self.assertEqual(parsed.citations.operator, "approx")
        self.assertEqual(parsed.citations.tolerance, 10)

    def test_number_constraints(self):
        self.assertTrue(number_matches(2024, NumberConstraint("gt", 2022)))
        self.assertTrue(number_matches(100, NumberConstraint("gte", 100)))
        self.assertTrue(number_matches(95, NumberConstraint("approx", 100, 10)))
        self.assertFalse(number_matches(None, NumberConstraint("gte", 1)))

    def test_hard_filter_rejects_invalid_paper(self):
        parsed = parse_request("Find a paper about agents after 2022 with at least 100 citations.")
        paper = Paper(
            title="Example",
            authors=["A. Author"],
            year=2020,
            citation_count=200,
            citation_count_source="Semantic Scholar citationCount",
            url="https://example.com",
            abstract="agents",
            paper_id="1",
        )
        self.assertFalse(passes_constraints(paper, parsed))

    def test_relevance_gate_rejects_incidental_words(self):
        paper = Paper(
            title="QUANTUM ESPRESSO",
            authors=["A. Author"],
            year=2009,
            citation_count=1000,
            citation_count_source="Semantic Scholar citationCount",
            url="https://example.com",
            abstract="A next-generation project with augmented simulations.",
            paper_id="1",
        )
        self.assertFalse(is_relevant_enough(paper, "retrieval augmented generation"))

    def test_two_word_topic_needs_both_words(self):
        paper = Paper(
            title="Realist Synthesis for Public Health Programs",
            authors=["A. Author"],
            year=2019,
            citation_count=500,
            citation_count_source="Semantic Scholar citationCount",
            url="https://example.com",
            abstract="This paper is about public health programs.",
            paper_id="2",
        )
        self.assertFalse(is_relevant_enough(paper, "program synthesis"))


if __name__ == "__main__":
    unittest.main()
