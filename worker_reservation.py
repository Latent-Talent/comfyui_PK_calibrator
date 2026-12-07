"""Exclusive non-workflow tasks at the native ComfyUI worker boundary.

Install before ComfyUI starts its single prompt worker. Only get() is adapted;
normal workflow items still use the original PromptQueue.get implementation.
No fake queue item, progress node, history entry, or queue-wide interrupt.
"""
import logging

log=logging.getLogger(__name__)


class WorkerReservation:
    def __init__(self, queue, interrupt, interrupt_exception=None):
        # Fail closed on incompatible implementations, rather than running GPU
        # work in an unrelated thread or racing an active workflow.
        if not all(hasattr(queue,k) for k in ("mutex","not_empty","queue","get","currently_running")):
            raise RuntimeError("Unsupported ComfyUI prompt queue implementation.")
        self.queue=queue
        self.interrupt=interrupt
        # ComfyUI's interruption is a BaseException, not an Exception.
        self.handled_errors=(Exception,) if interrupt_exception is None else (Exception, interrupt_exception)
        self.original_get=queue.get
        self.pending=None
        self.running=None
        queue.get=self.get

    def busy(self):
        with self.queue.not_empty:
            return self.pending is not None or self.running is not None

    def submit(self, token, work, on_error):
        with self.queue.not_empty:
            if self.pending is not None or self.running is not None:
                raise RuntimeError("The Dataset Manager worker is already reserved.")
            self.pending=(token,work,on_error)
            self.queue.not_empty.notify_all()

    def cancel(self, token):
        with self.queue.not_empty:
            if self.pending is not None and self.pending[0]==token:
                self.pending=None
                self.queue.not_empty.notify_all()
                return "pending"
            if self.running==token:
                # Only the current reserved task can receive this interrupt.
                self.interrupt(True)
                return "running"
            return "finished"

    def get(self, timeout=None):
        q=self.queue
        with q.not_empty:
            # Match upstream timeout/notification semantics so flags, memory
            # management and worker housekeeping continue to function.
            if self.pending is None and not q.queue:
                q.not_empty.wait(timeout=timeout)
            if self.pending is None:
                if q.queue:
                    # Atomic with the reservation check; original get uses an
                    # RLock and cannot block because the heap is nonempty.
                    return self.original_get(timeout=0)
                return None
            token,work,on_error=self.pending
            self.pending=None
            self.running=token
            self.interrupt(False)
        # Do not hold the queue mutex during GPU work. New workflows can be
        # enqueued, inspected, or removed while the sole worker is reserved.
        try:
            work()
        except self.handled_errors as exc:
            if isinstance(exc, Exception):
                log.exception("Dataset Manager reserved worker task failed")
            try:
                on_error(exc)
            except Exception:
                log.exception("Dataset Manager error handler failed")
        finally:
            with q.not_empty:
                # No normal workflow can start until this get() returns.
                try:
                    self.interrupt(False)
                finally:
                    self.running=None
                    q.not_empty.notify_all()
        # Return to the standard worker loop for flags and housekeeping.
        return None
