import threading
import unittest
from worker_reservation import WorkerReservation


class FakeQueue:
    def __init__(self):
        self.mutex=threading.RLock()
        self.not_empty=threading.Condition(self.mutex)
        self.queue=[]
        self.currently_running={}
    def get(self,timeout=None):
        with self.not_empty:
            if self.queue:
                return self.queue.pop(0),0
            return None


class ReservationTests(unittest.TestCase):
    def setUp(self):
        self.q=FakeQueue()
        self.interrupts=[]
        self.gate=WorkerReservation(self.q,self.interrupts.append)
    def test_reserved_task_precedes_pending_workflow(self):
        self.q.queue.append("workflow")
        seen=[]
        self.gate.submit("job",lambda:seen.append("rewrite"),lambda e:None)
        self.assertIsNone(self.q.get(timeout=0))
        self.assertEqual(seen,["rewrite"])
        self.assertEqual(self.q.get(timeout=0),("workflow",0))
        self.assertEqual(self.interrupts,[False,False])
    def test_cancel_pending(self):
        self.gate.submit("job",lambda:self.fail("cancelled task ran"),lambda e:None)
        self.assertEqual(self.gate.cancel("job"),"pending")
        self.assertIsNone(self.q.get(timeout=0))
        self.assertEqual(self.interrupts,[])
    def test_error_releases_worker(self):
        errors=[]
        def fail(): raise ValueError("failure")
        self.gate.submit("job",fail,errors.append)
        self.assertIsNone(self.q.get(timeout=0))
        self.assertIsInstance(errors[0],ValueError)
        self.assertIsNone(self.gate.running)
        self.q.queue.append("workflow")
        self.assertEqual(self.q.get(timeout=0),("workflow",0))
    def test_cancel_only_matching_running_job_and_queue_stays_open(self):
        started=threading.Event(); release=threading.Event()
        def work():
            started.set()
            release.wait(2)
        self.gate.submit("job",work,lambda e:None)
        worker=threading.Thread(target=lambda:self.q.get(timeout=0))
        worker.start()
        try:
            self.assertTrue(started.wait(1))
            with self.q.mutex:
                self.q.queue.append("workflow")
            self.assertEqual(self.gate.cancel("other"),"finished")
            self.assertEqual(self.gate.cancel("job"),"running")
            self.assertEqual(self.interrupts,[False,True])
        finally:
            release.set();worker.join(2)
        self.assertEqual(self.interrupts,[False,True,False])
        self.assertEqual(self.q.get(timeout=0),("workflow",0))

    def test_native_interrupt_base_exception_releases_worker_and_notifies_job(self):
        class NativeInterrupt(BaseException): pass
        q=FakeQueue()
        interrupts=[]
        gate=WorkerReservation(q,interrupts.append,NativeInterrupt)
        errors=[]
        def work(): raise NativeInterrupt()
        gate.submit("job",work,errors.append)
        self.assertIsNone(q.get(timeout=0))
        self.assertIsInstance(errors[0],NativeInterrupt)
        self.assertFalse(gate.busy())
        self.assertEqual(interrupts,[False,False])
        q.queue.append("workflow")
        self.assertEqual(q.get(timeout=0),("workflow",0))
