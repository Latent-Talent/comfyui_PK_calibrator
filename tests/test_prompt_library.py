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

    def test_delete_preserves_shared_and_prepared_sets(self):
        with tempfile.TemporaryDirectory() as root:
            lib=PromptLibrary(root)
            lib.publish("A",[{"prompt":"shared"},{"prompt":"only A"},{"prompt":"shared"}])
            lib.publish("Prepared",[{"prompt":"shared","prepared_split":"train"}],kind="prepared")
            result=lib.delete("A")
            self.assertEqual(result["memberships_removed"],3)
            self.assertEqual(result["unique_prompts_removed"],1)
            self.assertEqual(result["unique_prompts_retained"],1)
            self.assertEqual(lib.stats()["prompts"],1)
            self.assertEqual(lib.rows("Prepared"),[{"prompt":"shared","prepared_split":"train"}])
            self.assertFalse(lib.exists("A"))
            lib.publish("A",[{"prompt":"replacement"}])
            self.assertEqual(lib.rows("A"),[{"prompt":"replacement"}])

    def test_delete_legacy_does_not_resurrect(self):
        with tempfile.TemporaryDirectory() as root:
            path=Path(root)/"Old.jsonl"
            path.write_text('{"prompt":"old"}\n',encoding="utf-8")
            lib=PromptLibrary(root)
            self.assertTrue(lib.exists("Old"))
            lib.delete("Old")
            self.assertTrue(path.exists())
            self.assertFalse(PromptLibrary(root).exists("Old"))
            lib.publish("Old",[{"prompt":"new"}])
            self.assertEqual(lib.rows("Old"),[{"prompt":"new"}])

    def test_delete_invalid_name(self):
        with tempfile.TemporaryDirectory() as root:
            lib=PromptLibrary(root)
            with self.assertRaises(ValueError): lib.delete("../outside")
            with self.assertRaises(ValueError): lib.delete("Missing")

    def test_delete_membership_preserves_shared_text_and_sparse_ordinals(self):
        with tempfile.TemporaryDirectory() as root:
            lib=PromptLibrary(root)
            lib.publish("A",[{"prompt":"shared","image_id":1},{"prompt":"unique"},{"prompt":"shared","image_id":2}])
            lib.publish("B",[{"prompt":"shared"}])
            def identity(ordinal):
                with lib.connect() as db:
                    row=db.execute("""SELECT m.dataset_id,m.ordinal,m.rowid AS membership_rowid,m.prompt_id,p.text,m.metadata
                        FROM memberships m JOIN prompts p ON p.id=m.prompt_id JOIN datasets d ON d.id=m.dataset_id
                        WHERE d.name='A' AND m.ordinal=?""",(ordinal,)).fetchone()
                    return lib.membership_identity(row)
            first,second,third=identity(0),identity(1),identity(2)
            result=lib.delete_membership("A",**first)
            self.assertEqual(result["remaining"],2)
            self.assertEqual(identity(2),third)
            self.assertEqual(lib.stats()["prompts"],2)
            with self.assertRaises(ValueError):lib.delete_membership("A",**first)
            with self.assertRaises(ValueError):lib.delete_membership("A",ordinal=2,membership_token=second["membership_token"])
            lib.delete_membership("A",**second)
            self.assertEqual(lib.stats()["prompts"],1)
            lib.delete_membership("A",**third)
            self.assertEqual(lib.rows("A"),[])
            self.assertEqual(lib.rows("B"),[{"prompt":"shared"}])
