import tempfile
import unittest
from pathlib import Path
from prompt_library import PromptLibrary

class LibraryTests(unittest.TestCase):
    def test_shared_text_and_metadata(self):
        with tempfile.TemporaryDirectory() as root:
            lib=PromptLibrary(root)
            lib.publish("A",[{"prompt":"same text","source":"one","image_id":1}])
            lib.publish("B",[{"prompt":"same text","source":"two","image_id":2}])
            self.assertEqual(lib.stats()["prompts"],1)
            self.assertEqual(lib.stats()["memberships"],2)
            self.assertEqual(lib.rows("B")[0]["image_id"],2)
            self.assertTrue(lib.export("A").is_file())
            with self.assertRaises(FileExistsError): lib.publish("A",[{"prompt":"new"}])
    def test_migrate_and_rollback(self):
        with tempfile.TemporaryDirectory() as root:
            p=Path(root)/"Old.jsonl"
            p.write_text('{"prompt":"old"}\n',encoding="utf-8")
            lib=PromptLibrary(root)
            self.assertEqual(lib.info(),[{"name":"Old","count":1}])
            self.assertEqual(lib.stats()["prompts"],1)
            self.assertTrue(p.exists())
            with self.assertRaises(ValueError): lib.publish("Invalid",[{"prompt":"valid"},{}])
            self.assertFalse(lib.exists("Invalid"))
            self.assertEqual(lib.stats()["prompts"],1)
    def test_bad_legacy_preserved(self):
        with tempfile.TemporaryDirectory() as root:
            p=Path(root)/"Bad.jsonl"
            p.write_text('not json',encoding="utf-8")
            lib=PromptLibrary(root)
            self.assertEqual(lib.info(),[])
            self.assertEqual(len(lib.stats()["migration_errors"]),1)
            self.assertTrue(p.exists())
