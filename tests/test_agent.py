import tempfile
import unittest
from pathlib import Path

from app import Agent, DocumentStore, ModelClient


class ScriptedModel(ModelClient):
    def __init__(self, responses: list[str]) -> None:
        self.responses = iter(responses)

    @property
    def enabled(self) -> bool:
        return True

    def complete(self, system: str, prompt: str) -> str:
        return next(self.responses)


class AgentTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()
        path = Path(self.temporary_directory.name) / "library.json"
        self.store = DocumentStore(path)
        self.model = ModelClient()

    def tearDown(self) -> None:
        self.temporary_directory.cleanup()

    def test_agent_retrieves_iteratively_for_multi_part_questions(self) -> None:
        self.store.add(
            "alpha.txt",
            "Alpha is a green framework used for rapid prototyping and testing.",
        )
        self.store.add(
            "beta.md",
            "Beta is a blue framework designed for secure production deployments.",
        )

        result = Agent(self.store, self.model).run(
            "What is Alpha and what is Beta?"
        )

        searches = [step for step in result["trace"] if step["kind"] == "retrieval"]
        self.assertGreaterEqual(len(searches), 2)
        self.assertEqual({source["name"] for source in result["sources"]}, {
            "alpha.txt",
            "beta.md",
        })
        self.assertIn("[S1]", result["answer"])
        self.assertIn("[S2]", result["answer"])

    def test_model_agent_retrieves_again_when_evidence_is_incomplete(self) -> None:
        self.store.add("alpha.txt", "Alpha is a green framework for prototyping.")
        self.store.add("beta.txt", "Beta is a blue framework for production.")
        model = ScriptedModel(
            [
                '{"action":"retrieve","query":"alpha"}',
                '{"action":"retrieve","query":"beta"}',
                '{"action":"answer","answer":"Alpha is for prototyping [S1]. Beta is for production [S2]."}',
            ]
        )

        result = Agent(self.store, model).run("Compare Alpha and Beta.")

        searches = [step for step in result["trace"] if step["kind"] == "retrieval"]
        self.assertEqual(len(searches), 2)
        self.assertEqual([step["query"] for step in searches], ["alpha", "beta"])
        self.assertIn("[S1]", result["answer"])
        self.assertIn("[S2]", result["answer"])

    def test_agent_skips_retrieval_for_greetings(self) -> None:
        result = Agent(self.store, self.model).run("Hello!")

        self.assertEqual(result["mode"], "direct")
        self.assertFalse(any(step["kind"] == "retrieval" for step in result["trace"]))

    def test_agent_explains_empty_library(self) -> None:
        result = Agent(self.store, self.model).run("What is in my research notes?")

        self.assertIn("library is empty", result["trace"][0]["detail"])
        self.assertIn("don't have any documents", result["answer"])

    def test_store_rejects_unsupported_and_empty_documents(self) -> None:
        with self.assertRaisesRegex(ValueError, r"\.txt or \.md"):
            self.store.add("report.pdf", "not supported")
        with self.assertRaisesRegex(ValueError, "empty"):
            self.store.add("notes.txt", "  ")


if __name__ == "__main__":
    unittest.main()
