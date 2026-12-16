import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from rag_assistant import Chunk, TfidfIndex, answer_question, chunk_text, load_notes

SAMPLE_NOTES = os.path.join(os.path.dirname(__file__), "..", "sample_notes")


class ChunkingTests(unittest.TestCase):
    def test_chunk_text_splits_long_notes(self):
        text = "# Title\n\n" + ("Sentence about backups. " * 80)
        chunks = chunk_text(text, max_chars=300)
        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(len(chunk) <= 400 for chunk in chunks))


class RankingTests(unittest.TestCase):
    def setUp(self):
        self.index = TfidfIndex(load_notes(SAMPLE_NOTES))

    def test_dmarc_question_ranks_email_security_first(self):
        results = self.index.search("How should I roll out DMARC policy to reject?")
        self.assertTrue(results)
        self.assertEqual(results[0].source, "email-security.md")

    def test_backup_question_ranks_accounts_note_first(self):
        results = self.index.search("Why test restoring backups against ransomware?")
        self.assertTrue(results)
        self.assertEqual(results[0].source, "accounts-and-backups.md")

    def test_results_carry_citations(self):
        payload = answer_question(self.index, "What makes ticket triage a safe AI automation?")
        self.assertTrue(payload["results"])
        top = payload["results"][0]
        self.assertEqual(top["source"], "practical-ai-automation.md")
        self.assertIn("chunk_index", top)
        self.assertGreater(top["score"], 0)

    def test_unrelated_question_returns_no_results(self):
        results = self.index.search("zebra quantum banana helicopter")
        self.assertEqual(results, [])

    def test_index_works_on_in_memory_chunks(self):
        chunks = [
            Chunk(source="a.md", index=0, text="Cats sleep on warm windowsills."),
            Chunk(source="b.md", index=0, text="Dogs need daily walks and training."),
        ]
        results = TfidfIndex(chunks).search("daily walks for dogs")
        self.assertEqual(results[0].source, "b.md")


if __name__ == "__main__":
    unittest.main()
