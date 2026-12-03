"""Offline tests of safe Git updates using temporary real repositories."""
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import extension_update as update


class ExtensionUpdateTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        self.remote=self.root/"upstream"
        self.remote.mkdir()
        self.local=self.root/"local"
        self.git(self.remote,"init","-b","main")
        (self.remote/".gitignore").write_text("__pycache__/\n*.py[cod]\n")
        self.git(self.remote,"add",".gitignore")
        self.commit(self.remote,"one")
        self.git(self.root,"clone",str(self.remote),str(self.local))
        self.first=update.head(self.local)
        self.git(self.local,"remote","set-url","origin",update.UPSTREAM)
        self.commit(self.remote,"two")
        self.latest=update.head(self.remote)
        patcher=patch.object(update,"UPSTREAM",str(self.remote))
        patcher.start()
        self.addCleanup(patcher.stop)

    def git(self,root,*args):
        return subprocess.run(["git","-c","user.name=Test","-c","user.email=test@example.invalid",*args],
                              cwd=root,check=True,capture_output=True,text=True).stdout.strip()

    def commit(self,root,text):
        (root/"example.txt").write_text(text,encoding="utf-8")
        self.git(root,"add","example.txt")
        self.git(root,"commit","-m",text)

    def test_check_install_and_restart(self):
        status=update.check(self.local,running=self.first)
        self.assertEqual(status["status"],"available")
        self.assertEqual(update.head(self.local),self.first)
        self.assertEqual((self.local/"example.txt").read_text(),"one")
        self.assertEqual(update.install(self.first,self.latest,self.local),self.latest)
        self.assertEqual((self.local/"example.txt").read_text(),"two")
        self.assertEqual(update.check(self.local,running=self.first)["status"],"restart_required")
        self.assertEqual(update.check(self.local,running=self.latest)["status"],"current")

    def test_dirty_checkout_is_preserved(self):
        (self.local/"example.txt").write_text("local edit")
        self.assertEqual(update.check(self.local)["status"],"blocked")
        with self.assertRaises(update.UpdateError):
            update.install(self.first,self.latest,self.local)
        self.assertEqual((self.local/"example.txt").read_text(),"local edit")
        self.assertEqual(update.head(self.local),self.first)

    def test_generated_bytecode_does_not_block_update(self):
        cache=self.local/"__pycache__"
        cache.mkdir()
        (cache/"example.pyc").write_bytes(b"generated")
        self.assertEqual(update.check(self.local)["status"],"available")
        self.assertEqual(update.install(self.first,self.latest,self.local),self.latest)
        self.assertTrue((cache/"example.pyc").exists())

    def test_untracked_file_blocks_install(self):
        (self.local/"local.txt").write_text("keep")
        self.assertEqual(update.check(self.local)["status"],"blocked")
        with self.assertRaises(update.UpdateError):
            update.install(self.first,self.latest,self.local)
        self.assertEqual((self.local/"local.txt").read_text(),"keep")

    def test_divergent_and_wrong_branch(self):
        self.commit(self.local,"different")
        self.assertEqual(update.check(self.local)["status"],"blocked")
        with self.assertRaises(update.UpdateError):
            update.install(update.head(self.local),self.latest,self.local)
        self.git(self.local,"checkout","-b","experiment")
        self.assertEqual(update.check(self.local)["status"],"blocked")

    def test_changed_remote_requires_new_check(self):
        self.commit(self.remote,"three")
        with self.assertRaises(update.UpdateError):
            update.install(self.first,self.latest,self.local)
        self.assertEqual(update.head(self.local),self.first)

    def test_wrong_origin_and_nested_directory(self):
        self.git(self.local,"remote","set-url","origin","https://example.invalid/fork.git")
        self.assertEqual(update.check(self.local)["status"],"blocked")
        nested=self.local/"nested"
        nested.mkdir()
        with self.assertRaises(update.UpdateError):
            update.checkout(nested)


if __name__=="__main__":
    unittest.main()
