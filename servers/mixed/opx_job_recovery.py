"""Bounded, job-ID-aware startup recovery for QM SDK 1.1.7.
No machine-wide queue clear, reconnect, or automatic duplicate submission.
Private SDK queue fields are deliberately isolated here; revalidate on upgrade.
"""
import logging
import time
import betterproto
from qm.exceptions import QMTimeoutError
from qm.jobs.qm_job import QmJob
from qm.program._execution_overrides_schema import ExecutionOverridesSchema

class SafeStartRetry(RuntimeError):
    """Known job was confirmed terminal after startup timeout."""

class UncertainJob(RuntimeError):
    """Cannot establish job ownership/state; fail closed."""

class JobStartup:
    def __init__(self,queue,*,sleep=time.sleep,clock=time.monotonic,job_factory=QmJob,
                 deadline=60.,max_timeouts=5):
        self.queue=queue
        self.sleep=sleep;self.clock=clock;self.job_factory=job_factory
        self.deadline=deadline;self.max_timeouts=max_timeouts
        self.job_id=None
        self.unknown_submission=False
        self.job=None

    def status(self):
        status=self.queue._job_manager.get_job_execution_status(self.job_id,self.queue.machine_id)
        return betterproto.which_one_of(status,"status")[0]

    def _wait(self):
        end=self.clock()+self.deadline;failures=0
        while self.clock()<end:
            try:
                state=self.status()
                if state in ("running","completed"):
                    # QmJob's constructor itself makes a status RPC. Retry
                    # this same ID if that RPC times out.
                    job=self.job_factory(job_id=self.job_id,machine_id=self.queue.machine_id,
                        frontend_api=self.queue._frontend,capabilities=self.queue._capabilities,
                        store=self.queue._store)
                    self.job=job
                    return job
                if state not in ("pending","loading"):
                    raise RuntimeError(f"OPX job {self.job_id}: startup state {state!r}")
                self.sleep(.2)
            except QMTimeoutError:
                failures+=1
                logging.warning("OPX status timeout for known job %s (%s/%s)",
                                self.job_id,failures,self.max_timeouts)
                if failures>=self.max_timeouts:break
                self.sleep(min(2**(failures-1),8))
        raise TimeoutError(f"OPX startup status deadline exceeded for {self.job_id}")

    def start(self,program_id):
        if self.unknown_submission or self.job_id is not None:
            raise UncertainJob("OPX_RECOVERY_BLOCKED: prior submission not reconciled")
        # SDK add_compiled normally constructs QmPendingJob before returning
        # the ID. Separate the two operations so a status timeout cannot lose it.
        self.unknown_submission=True
        try:
            job_id=self.queue._frontend.add_compiled_to_queue(
                machine_id=self.queue.machine_id,program_id=program_id,
                execution_overrides=ExecutionOverridesSchema().load({}))
        except Exception as exc:
            raise UncertainJob("OPX_RECOVERY_BLOCKED: submission outcome unknown; inspect QM dashboard before restart") from exc
        if not job_id:
            raise UncertainJob("OPX_RECOVERY_BLOCKED: empty job ID from submission")
        self.job_id=job_id;self.unknown_submission=False
        logging.info("OPX submitted job %s",job_id)
        try:
            return self._wait()
        except (QMTimeoutError,TimeoutError) as exc:
            # Retry the run only after explicit confirmation that this job is
            # no longer running or queued. Never re-submit here.
            self.stop()
            raise SafeStartRetry("OPX_START_RETRY_SAFE: startup timed out; exact job confirmed terminal") from exc
        except Exception:
            self.stop()
            raise

    def stop(self):
        if self.unknown_submission:
            raise UncertainJob("OPX_RECOVERY_BLOCKED: unknown submission; manual inspection required")
        if self.job_id is None:return
        job_id=self.job_id
        # Query exact job ID. Removing a pending job can race with its start;
        # recheck status and halt only that job if it becomes running.
        for attempt in range(self.max_timeouts):
            try:
                state=self.status()
                if state in ("completed","canceled","error"):
                    self.job_id=None;self.job=None
                    return
                if state in ("pending","loading"):
                    self.queue.remove_by_id(job_id)
                elif state=="running":
                    self.queue._job_manager.halt(job_id)
                else:
                    logging.warning("OPX job %s unrecognized state %r",job_id,state)
                self.sleep(.25)
            except QMTimeoutError:
                logging.warning("OPX cleanup status/action timeout for %s (%s/%s)",job_id,attempt+1,self.max_timeouts)
                self.sleep(min(2**attempt,8))
        # One final read-only confirmation, including after last halt attempt.
        try:
            if self.status() in ("completed","canceled","error"):
                self.job_id=None;self.job=None
                return
        except QMTimeoutError:
            pass
        raise UncertainJob(f"OPX_RECOVERY_BLOCKED: cannot confirm termination of job {job_id}; inspect QM dashboard")
