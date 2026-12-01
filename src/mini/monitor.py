"""
Drive a memoized experiment to completion with a live Rich progress display.

``mini run <exp> --watch`` ticks the orchestration to launch each stage, then *polls the durable memo records* (never re-ticking to poll — see todo, "Keep `tick` (drive) distinct from polling (read)") and renders a live bar per task until the in-flight set settles, advancing the DAG stage by stage until done.

Ctrl-C only stops *watching*: the task workers are detached subprocesses, so they keep running. Re-running the same command reattaches — completed steps are memo hits and in-flight tasks aren't relaunched — so monitoring just resumes.
"""

from __future__ import annotations

import time
from typing import Any

from rich.console import Console
from rich.markup import escape
from rich.progress import (
    BarColumn,
    Progress,
    TaskID,
    TaskProgressColumn,
    TextColumn,
    TimeElapsedColumn,
)

from mini.apparatus import Apparatus
from mini.experiment import Experiment
from mini.memo import PollCache
from mini.orchestration import BudgetExpired, held_ready, tick
from mini.runs import SETTLED, RunState, in_declared_phase, is_queued, progress_age, stale_heartbeat, stale_progress

__all__ = ["drive_and_watch", "watch"]

_COLOR = {
    RunState.RUNNING: "cyan",
    RunState.DONE: "green",
    RunState.FAILED: "red",
    RunState.CANCELLED: "yellow",
}
_QUEUED_COLOR = "blue"  # launched but no worker yet (RUNNING record, no env)


def _fmt_metrics(metrics: dict[str, float]) -> str:
    return "  ".join(f"{k}={v:g}" for k, v in metrics.items())


def _rec_state(rec: dict[str, Any]) -> RunState:
    return RunState(rec["state"]) if rec.get("state") else RunState.PENDING


def _bar_desc(rec: dict[str, Any], queued: bool) -> str:
    """The label for one task's bar: key + liveness tell + message/metrics/error."""
    desc = rec["key"]
    if queued:
        desc += " — queued"
    elif stale_heartbeat(rec):
        desc += " — ♥ stale, worker may be dead"
    elif stale_progress(rec):  # heartbeat fresh but step frozen: the wedge signature
        desc += " — ⚠ no step progress, worker may be wedged"
    elif in_declared_phase(rec) and (phase := rec.get("phase")):
        desc += f" — ⋯ {phase}"  # the step is frozen because this span has no steps to report
    if rec.get("message"):
        desc += f" — {rec['message']}"
    if rec.get("metrics"):
        desc += f"  {_fmt_metrics(rec['metrics'])}"
    if rec.get("error"):
        desc += f"  !! {rec['error']}"
    return desc


def _bar_state(rec: dict[str, Any]) -> tuple[str, int, int | None]:
    """What one record puts on its bar: the styled label, the step, and the span (``None`` = unknown, which pulses)."""
    state = _rec_state(rec)
    step, total = rec.get("step", 0), rec.get("total", 0)
    if state == RunState.DONE:  # prep steps emit no progress; show them full
        total = total or 1
        step = total
    elif state in (RunState.FAILED, RunState.CANCELLED):
        total = total or 1
    queued = is_queued(rec)  # RUNNING claimed, but no worker has started yet
    color = _QUEUED_COLOR if queued else _COLOR.get(state, "white")
    desc = f"[{color}]{escape(_bar_desc(rec, queued))}[/]"  # escape: errors/messages may hold [...]
    return desc, step, total or None


# How long a display whose *only* moving part is a clock may sit before it is worth
# repainting: the elapsed column counts in whole seconds, so anything faster redraws
# a picture identical to the one already on screen.
_CLOCK_S = 1.0
# A bar with no known span pulses, and an animation wants frames. Rich's own cadence,
# so the one case that needs the frames keeps exactly the smoothness it has today.
_PULSE_S = 0.1


class _Bars:
    """One live bar per task key, and the judgment of when to repaint them.

    Rich normally drives a ``Progress`` from a thread that repaints ten times a second whether or not anything moved, and each repaint erases every row from the bottom upward before rewriting them top down. Every row is therefore blank for a moment on each frame, and the further down a row sits the longer that moment lasts — which is why the top row looks settled while the ones below it flicker.

    Nothing here changes faster than the poll that feeds it, so most of those frames redraw a picture identical to the one already showing. This drives the repaint instead, and only when a reader would see a difference: when a bar's own state moves, once a second while a clock is still counting, and at Rich's own cadence while a bar with no known span is pulsing. A display whose tasks have all settled repaints not at all.
    """

    def __init__(self, progress: Progress) -> None:
        self._progress = progress
        self._ids: dict[str, TaskID] = {}
        self._shown: dict[str, tuple[str, int, int | None]] = {}
        self._stopped: set[str] = set()
        self._painted_at = 0.0

    def update(self, records: list[dict[str, Any]]) -> None:
        """Reflect the latest memo records onto the bars, repainting only if that changed what a reader sees."""
        moved = False
        for rec in records:
            key = rec["key"]
            shape = _bar_state(rec)
            desc, step, total = shape
            if key not in self._ids:
                self._ids[key] = self._progress.add_task(desc, total=total)
            if self._shown.get(key) != shape:
                self._progress.update(self._ids[key], completed=step, total=total, description=desc)
                self._shown[key] = shape
                moved = True
            # Freeze a settled task's clock: it has stopped meaning anything, and with
            # nothing left counting there is nothing left to repaint for. Once only —
            # ``stop_task`` re-stamps the stop time on every call, which would let the
            # elapsed column creep on and leave a wrong final reading behind.
            if key not in self._stopped and _rec_state(rec) in SETTLED:
                self._progress.stop_task(self._ids[key])
                self._stopped.add(key)
        if moved or time.monotonic() - self._painted_at >= self._quiescent_for():
            self._progress.refresh()
            self._painted_at = time.monotonic()

    def _quiescent_for(self) -> float:
        """How long the display may go unpainted while nothing but time passes."""
        live = [t for t in self._progress.tasks if t.start_time is not None and t.stop_time is None]
        if any(t.total is None for t in live):
            return _PULSE_S
        return _CLOCK_S if live else float("inf")


def _progress(console: Console | None) -> Progress:
    """The shared live-bar layout (one row per task key).

    ``auto_refresh`` is off because :class:`_Bars` decides when to repaint — see its docstring for why a timer-driven redraw flickers here. Rich still paints on its own at the two moments that matter regardless: ``start`` shows the empty display, ``stop`` leaves the final state on screen, and a log record printed through the console redraws the bars beneath it.
    """
    return Progress(
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TaskProgressColumn(),
        TimeElapsedColumn(),
        console=console or Console(),
        auto_refresh=False,
    )


def _stale_reason(rec: dict[str, Any]) -> str | None:
    """The liveness worry on a RUNNING record, if any (both are display-only hints)."""
    if stale_heartbeat(rec):
        return "heartbeat stale — worker may be dead"
    if stale_progress(rec):  # emitting but not advancing: the wedge signature
        return f"no step progress for {progress_age(rec):.0f}s — worker may be wedged"
    return None


def watch(
    apparatus: Apparatus,
    *,
    poll: float = 0.5,
    console: Console | None = None,
    timeout: float | None = None,
) -> tuple[list[dict[str, Any]], str, str | None]:
    """Watch a run this process did *not* launch, until it settles or needs a hand.

    The read-only twin of ``drive_and_watch``: it polls the durable records and reaps vanished workers, but never ``tick``s — so it never launches work. Use it to watch a detached/Modal run from another process (``mini watch <name>``); contrast ``run --watch``, which also drives the DAG forward.

    Returns ``(current_records, outcome, reason)`` where *outcome* is:

    - ``"settled"`` — every current task settled (*reason* is ``None``);
    - ``"attention"`` — something *happened* that a monitor should act on now, rather than waiting for the rest of the stage: a task settled FAILED/CANCELLED that wasn't terminal when the watch began (e.g. a watchdog fired, or a vanished worker was reaped), or a RUNNING task's liveness went stale (stale heartbeat / frozen step, held across two consecutive polls — the thresholds themselves are the debounce);
    - ``"advance"`` — the lead of a ``map(lead=True)`` has compiled, so a tick would launch the cells held for it (*reason* says which);
    - ``"timeout"`` — *timeout* seconds elapsed with work still in flight.

    Terminal tasks from *before* the watch never trigger attention (a run deliberately advanced past a failed cell would otherwise wake every watcher immediately). Lets ``KeyboardInterrupt`` propagate (the caller reports; workers live on).
    """
    store = apparatus.memo_store()
    cache = PollCache()  # serve the settled tail from memory; poll only what's in flight
    deadline = time.monotonic() + timeout if timeout else None
    baseline: set[str] | None = None  # keys already terminal at the first poll
    stale_polls: dict[str, int] = {}  # consecutive polls a key has looked stale
    held = store.meta().get("held") or {}  # set by a tick, which this watch never does
    with _progress(console) as progress:
        bars = _Bars(progress)
        while True:
            apparatus.enforce_budget(store)  # tear down a run past its wall-clock budget (→ CANCELLED)
            records = cache.records(store)
            apparatus.reap_dead(store, records)  # settle vanished workers — read-only path, never relaunches
            bars.update(records)
            # Settle on the *current* records only: a superseded key (fn edited,
            # config removed) will never be requested again, so waiting on its
            # record would watch forever. Split each poll — another process may
            # tick (and re-key) while we watch.
            current, _ = store.split_current(records)
            terminal = {
                r["key"]: _rec_state(r) for r in current if _rec_state(r) in (RunState.FAILED, RunState.CANCELLED)
            }
            if baseline is None:
                baseline = set(terminal)
            if current and all(_rec_state(r) in SETTLED for r in current):
                return current, "settled", None
            if fresh := sorted(terminal.keys() - baseline):
                return current, "attention", f"{fresh[0]} settled {terminal[fresh[0]]}"
            if held and (why := held_ready(held, current)):
                return current, "advance", why
            for rec in current:
                key = rec["key"]
                stale_polls[key] = stale_polls.get(key, 0) + 1 if (why := _stale_reason(rec)) else 0
                if why and stale_polls[key] >= 2:  # held across polls — not a read racing an update
                    return current, "attention", f"{key}: {why}"
            if deadline is not None and time.monotonic() >= deadline:
                return current, "timeout", f"still in flight after {timeout:.0f}s"
            time.sleep(poll)


def drive_and_watch(
    experiment: Experiment,
    apparatus: Apparatus,
    *,
    poll: float = 0.5,
    console: Console | None = None,
    keep_stale: bool = False,
) -> Any:
    """Drive *experiment* to completion on *apparatus*, rendering a live bar.

    Returns the orchestration's payload on completion. Propagates ``TaskFailed`` (or an ``ExceptionGroup`` of them) raised by ``tick`` when a depended-on task has settled terminally — ``tick`` won't relaunch it, so re-ticking surfaces the failure rather than spinning. Lets ``KeyboardInterrupt`` propagate too (the caller reports; detached workers live on). *keep_stale* is passed through to each ``tick`` (serve DONE results whose code has since changed).
    """
    store = apparatus.memo_store()
    with _progress(console) as progress:
        bars = _Bars(progress)
        while True:
            if store.budget_expired():  # don't launch a new stage past the deadline
                cancelled = apparatus.enforce_budget(store)
                bars.update(store.records())
                raise BudgetExpired(cancelled)
            done, payload = tick(experiment, apparatus, keep_stale=keep_stale)  # advance DAG, launch missing work
            # A tick can launch new keys and reset retried ones, so the cache for
            # this stage starts fresh — only the settled tail *within* a poll loop
            # is immutable, which is where the cheap re-reads pay off.
            cache = PollCache()
            bars.update(cache.records(store))
            if done:
                return payload
            held = store.meta().get("held") or {}
            # Read-only poll until the in-flight set settles — no re-ticking.
            while True:
                if cancelled := apparatus.enforce_budget(store):  # over budget — tear down in-flight tasks
                    bars.update(store.records())
                    raise BudgetExpired(cancelled)
                records = cache.records(store)
                apparatus.reap_dead(store, records)  # settle vanished workers so a kill can't wedge the drain
                if any(r.get("state") == RunState.RUNNING and not r.get("pid") for r in records):
                    apparatus.launch_queued(store)  # and hand freed slots to queued tasks
                bars.update(records)
                if not any(r.get("state") == RunState.RUNNING for r in records):
                    break
                if held and held_ready(held, records):  # a lead has compiled: re-tick to launch its held cells
                    break
                time.sleep(poll)
            # Loop back to re-tick. Any terminal-but-not-DONE task (FAILED/CANCELLED)
            # the DAG depends on makes the re-tick raise (TaskFailed / ExceptionGroup)
            # rather than spin — tick won't relaunch it. A failed task nothing awaits
            # is harmless: the re-tick just progresses past it.
