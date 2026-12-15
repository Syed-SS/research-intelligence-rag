
import asyncio
import threading
import time
from concurrent.futures import Future


class LifecycleError(RuntimeError):
    """Raised when the LightRAG lifecycle is unsafe."""


class AsyncOperationManager:
    """Serialize and track operations on one persistent event loop."""

    def __init__(self, loop, cleanup_timeout=10):
        if cleanup_timeout <= 0:
            raise ValueError("cleanup_timeout must be positive.")

        self.loop = loop
        self.cleanup_timeout = cleanup_timeout

        self._state_lock = threading.Lock()
        self._scheduling_lock = threading.Lock()
        self._unavailable_reason = None
        self._operation_lock = None

    @property
    def is_available(self):
        with self._state_lock:
            return self._unavailable_reason is None

    def _mark_unavailable(self, reason):
        with self._state_lock:
            if self._unavailable_reason is None:
                self._unavailable_reason = reason

    def _get_unavailable_reason(self):
        with self._state_lock:
            return self._unavailable_reason

    def run(self, coroutine, timeout):
        """Run an operation and verify its completion or cancellation."""

        if not asyncio.iscoroutine(coroutine):
            raise TypeError("A coroutine object is required.")

        if timeout <= 0:
            coroutine.close()
            raise ValueError("timeout must be positive.")

        if not self.is_available:
            coroutine.close()
            raise LifecycleError(
                f"Operations unavailable: {self._get_unavailable_reason()}"
            )

        if self.loop.is_closed() or not self.loop.is_running():
            coroutine.close()
            self._mark_unavailable("Background event loop is unavailable.")
            raise LifecycleError("Background event loop is unavailable.")

        result_future = Future()
        task_ready = threading.Event()
        task_done = threading.Event()

        task_holder = {}
        scheduling_aborted = threading.Event()

        async def execute():
            started = False

            try:
                if self._operation_lock is None:
                    self._operation_lock = asyncio.Lock()

                async with self._operation_lock:
                    if not self.is_available:
                        raise LifecycleError(
                            "Manager became unavailable before execution."
                        )

                    started = True
                    return await coroutine

            finally:
                # If cancelled while waiting for the lock, close the
                # original coroutine because it was never awaited.
                if not started:
                    coroutine.close()

        def create_task():
            with self._scheduling_lock:
                if scheduling_aborted.is_set() or not self.is_available:
                    coroutine.close()
                    if not result_future.done():
                        result_future.set_exception(
                            LifecycleError(
                                "Operation rejected because the manager "
                                "is unavailable."
                            )
                        )
                    task_ready.set()
                    task_done.set()
                    return

                try:
                    task = self.loop.create_task(execute())
                    task_holder["task"] = task
                    task_ready.set()

                    def operation_finished(completed_task):
                        try:
                            result = completed_task.result()
                        except BaseException as exc:
                            if not result_future.done():
                                result_future.set_exception(exc)
                        else:
                            if not result_future.done():
                                result_future.set_result(result)
                        finally:
                            task_done.set()

                    task.add_done_callback(operation_finished)

                except BaseException as exc:
                    coroutine.close()
                    if not result_future.done():
                        result_future.set_exception(exc)
                    task_ready.set()
                    task_done.set()

        deadline = time.monotonic() + timeout

        try:
            self.loop.call_soon_threadsafe(create_task)
        except RuntimeError as exc:
            coroutine.close()
            self._mark_unavailable("Unable to schedule on background loop.")
            raise LifecycleError(
                "Unable to schedule on background event loop."
            ) from exc

        remaining = max(0, deadline - time.monotonic())

        if not task_ready.wait(remaining):
            with self._scheduling_lock:
                if not task_ready.is_set():
                    scheduling_aborted.set()
                    self._mark_unavailable(
                        "Operation scheduling timed out."
                    )
                    raise TimeoutError(
                        "Operation could not be scheduled in time. "
                        "Manager is unavailable."
                    )

        remaining = max(0, deadline - time.monotonic())

        if task_done.wait(remaining):
            return result_future.result()

        # The caller's deadline expired. Request cancellation.
        task = task_holder.get("task")

        if task is not None and not task.done():
            try:
                self.loop.call_soon_threadsafe(task.cancel)
            except RuntimeError:
                self._mark_unavailable(
                    "Unable to request cancellation on background loop."
                )

        # Wait for the actual Task completion callback, not merely
        # the concurrent Future's cancellation state.
        if not task_done.wait(self.cleanup_timeout):
            self._mark_unavailable(
                "Cancellation cleanup could not be confirmed within "
                f"{self.cleanup_timeout} seconds."
            )

            raise TimeoutError(
                "Operation timed out and cleanup could not be confirmed. "
                "Further operations are blocked."
            )

        raise TimeoutError(
            f"Operation exceeded {timeout} seconds. "
            "Cancellation cleanup completed."
        )
