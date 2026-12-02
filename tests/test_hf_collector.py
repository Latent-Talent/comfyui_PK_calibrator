import threading
import unittest
from hf_collector import collect, validate

class FakeLibrary:
    def exists(self, name): return name == "Existing"

class Stream(list):
    def shuffle(self, **kwargs):
        self.shuffle_options = kwargs
        return self

class HFTests(unittest.TestCase):
    def test_stream_preserves_text_and_metadata(self):
        cfg=validate({"name":"Parti","count":2,"min_chars":1},FakeLibrary())
        rows=Stream([{"Prompt":"  A car  ","Category":"vehicles","URL":"ignore"},
                     {"Prompt":"a car"},{"Prompt":"A dog","Challenge":"counting"}])
        result,offset=collect(cfg,threading.Event(),lambda **kw:None,lambda *a,**kw:rows)
        self.assertEqual(len(result),2)
        self.assertEqual(result[0]["prompt"],"  A car  ")
        self.assertEqual(result[0]["hf_metadata"],{"Category":"vehicles"})
        self.assertEqual(result[1]["hf_repo"],"nateraw/parti-prompts")
        self.assertEqual(offset,3)
    def test_offset(self):
        cfg=validate({"name":"COCO","dataset":"coco","offset":1,"min_chars":1,"count":1},FakeLibrary())
        rows,offset=collect(cfg,threading.Event(),lambda **kw:None,
                            lambda *a,**kw:Stream([{"TEXT":"skip"},{"TEXT":"keep"}]))
        self.assertEqual(rows[0]["prompt"],"keep")
        self.assertEqual(offset,2)
    def test_cancel(self):
        cfg=validate({"name":"Cancel"},FakeLibrary())
        flag=threading.Event();flag.set()
        self.assertEqual(collect(cfg,flag,lambda **kw:None,lambda *a,**kw:None),([],0))
    def test_validation(self):
        for data in ({"name":"Existing"},{"name":"x","dataset":"unknown"},
                     {"name":"x","count":True},{"name":"x","min_chars":20,"max_chars":5}):
            with self.assertRaises(ValueError):validate(data,FakeLibrary())
