"""Worker processes of the vector environment: spawn, a command protocol over Pipe (design D4).

Each worker owns one :class:`~racing.train.batch.BatchCore`. Commands: ``("reset", seed)``,
``("step", actions)``, ``("close",)``; replies: ``("ok", payload)`` or ``("error",
traceback)``. An error in a worker is raised in the main process as ``RuntimeError`` with
the worker's traceback, and the pool is closed. The worker imports only numpy and the
core (no torch). Processes are daemons and are started with single-threaded BLAS.
"""

from __future__ import annotations

import multiprocessing as mp
import os
import traceback
from contextlib import contextmanager

import numpy as np

from racing.env import EnvConfig
from racing.physics import CarParams

from .batch import BatchCore

_BLAS_VARS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")
_START_TIMEOUT = 120.0     # s, building the track and the core in a fresh process
_JOIN_TIMEOUT = 3.0        # s


def worker_main(conn, track: str, n: int, env_cfg: EnvConfig, car: CarParams) -> None:
    """Loop of one worker process."""
    try:
        batch = BatchCore(track, n, env_cfg, car)
        conn.send(("ok", batch.obs_dim))
        while True:
            cmd = conn.recv()
            if cmd[0] == "step":
                conn.send(("ok", batch.step(cmd[1])))
            elif cmd[0] == "reset":
                conn.send(("ok", batch.reset(cmd[1])))
            elif cmd[0] == "close":
                break
            else:
                raise ValueError(f"unknown command {cmd[0]!r}")
    except (EOFError, KeyboardInterrupt, BrokenPipeError):
        pass                    # the main process is gone or interrupted: just exit
    except Exception:
        try:
            conn.send(("error", traceback.format_exc()))
        except Exception:
            pass
    finally:
        conn.close()


@contextmanager
def _single_threaded_blas():
    """Single-threaded BLAS in the environment inherited by processes started inside."""
    saved = {k: os.environ.get(k) for k in _BLAS_VARS}
    os.environ.update({k: "1" for k in _BLAS_VARS})
    try:
        yield
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


class WorkerPool:
    """M spawned worker processes with one batch of N cars each."""

    def __init__(self, track: str, m: int, n: int, env_cfg: EnvConfig, car: CarParams) -> None:
        ctx = mp.get_context("spawn")
        self.conns = []
        self.procs = []
        self.closed = False
        try:
            with _single_threaded_blas():
                for i in range(m):
                    parent, child = ctx.Pipe()
                    p = ctx.Process(
                        target=worker_main, args=(child, track, n, env_cfg, car),
                        name=f"racing-worker-{i}", daemon=True,
                    )
                    p.start()
                    child.close()
                    self.conns.append(parent)
                    self.procs.append(p)
            dims = self._gather(timeout=_START_TIMEOUT)
        except BaseException:
            self.close()
            raise
        self.obs_dim = int(dims[0])

    def _gather(self, timeout: float | None = None) -> list:
        out = []
        try:
            for i, c in enumerate(self.conns):
                if timeout is not None and not c.poll(timeout):
                    raise RuntimeError(f"worker {i} did not answer in {timeout:g} s")
                try:
                    status, payload = c.recv()
                except EOFError:
                    raise RuntimeError(f"worker {i} died (exit code {self.procs[i].exitcode})") from None
                if status == "error":
                    raise RuntimeError(f"worker {i} failed:\n{payload}")
                out.append(payload)
        except BaseException:
            self.close()
            raise
        return out

    def reset(self, seeds) -> list[np.ndarray]:
        for c, s in zip(self.conns, seeds):
            c.send(("reset", s))
        return self._gather()

    def step_async(self, chunks) -> None:
        for c, a in zip(self.conns, chunks):
            c.send(("step", a))

    def step_wait(self) -> list:
        return self._gather()

    def close(self) -> None:
        """Send close, join with a timeout, terminate the rest."""
        if self.closed:
            return
        self.closed = True
        for c in self.conns:
            try:
                c.send(("close",))
            except Exception:
                pass
        for p in self.procs:
            p.join(_JOIN_TIMEOUT)
        for p in self.procs:
            if p.is_alive():
                p.terminate()
                p.join(_JOIN_TIMEOUT)
        for c in self.conns:
            c.close()
