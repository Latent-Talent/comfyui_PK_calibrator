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


    def test_async_idle_worker_is_notified_on_submit_and_completion(self):
        import asyncio
        async def scenario():
            q=FakeQueue()
            gate=WorkerReservation(q,lambda _:None)
            # The async worker installs this callback AFTER custom nodes.
            loop=asyncio.get_running_loop()
            changed=asyncio.Event()
            q.on_change=lambda:loop.call_soon_threadsafe(changed.set)
            seen=[]
            gate.submit("job",lambda:seen.append("calibrate"),lambda e:None)
            await asyncio.wait_for(changed.wait(),1)
            changed.clear()
            self.assertIsNone(q.get(timeout=0))
            self.assertEqual(seen,["calibrate"])
            await asyncio.wait_for(changed.wait(),1)
            self.assertFalse(gate.busy())
        asyncio.run(scenario())

    def test_async_active_workflows_drain_before_reservation(self):
        self.q.currently_running={0:"async workflow",1:"another workflow"}
        self.q.queue.append("next workflow")
        seen=[]
        self.gate.submit("job",lambda:seen.append("calibration"),lambda e:None)
        self.assertIn("2 running workflows",self.gate.waiting_message())
        self.assertIsNone(self.q.get(timeout=0))
        self.assertEqual(seen,[])
        self.assertEqual(self.q.queue,["next workflow"])
        del self.q.currently_running[0]
        self.assertIsNone(self.q.get(timeout=0))
        self.assertEqual(seen,[])
        self.q.currently_running.clear()
        self.assertNotIn("current workflow",self.gate.waiting_message())
        self.assertIsNone(self.q.get(timeout=0))
        self.assertEqual(seen,["calibration"])
        self.assertEqual(self.q.get(timeout=0),("next workflow",0))

    def test_async_cancel_pending_notifies_scheduler(self):
        changed=[]
        self.q.on_change=lambda:changed.append(True)
        self.gate.submit("job",lambda:self.fail("cancelled job ran"),lambda e:None)
        self.assertEqual(self.gate.cancel("job"),"pending")
        self.assertEqual(changed,[True,True])
        self.assertFalse(self.gate.busy())

    def test_failed_wake_does_not_strand_reservation(self):
        def wake():
            raise RuntimeError("closed loop")
        self.q.on_change=wake
        with self.assertRaisesRegex(RuntimeError,"Could not wake"):
            self.gate.submit("job",lambda:None,lambda e:None)
        self.assertFalse(self.gate.busy())
