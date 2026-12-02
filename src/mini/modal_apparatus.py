"""
Apparatus for running sweeps on Modal infrastructure.

Example::

    from mini.modal_apparatus import ModalApparatus

    app = ModalApparatus("my-experiment").w(gpu="T4", timeout=3600)
    results = list(app.map(train, configs))
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import re
import secrets
import time
from contextlib import asynccontextmanager, nullcontext
from functools import wraps
from itertools import count
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Iterable, TypeVar, cast, override, AsyncGenerator

if TYPE_CHECKING:
    from mini.gc import GcIO

import cloudpickle
import modal

from mini._queues import QueueLike
from mini._tls import ensure_grpc_trusts_system_ca
from mini.apparatus import Apparatus
from mini.memo import MemoStore, RecordStore
from mini.modal_queue import ModalQueue
from mini.modal_volume import ModalVolume
from mini.progress import ProgressMessage, progress_context
from mini.progress_display import RichProgressDisplay
from mini.requirements import project_packages, uv_freeze
from mini.runs import experiments_root
from mini.store import (
    PROFILE_ENV,
    PUBLISH_REPO_ENV,
    STORE_BUCKET_ENV,
    Artifact,
    LocalStore,
    Store,
    _cas_key,
    _hf_token,
    active_profile,
    modal_environment,
    publish_repo,
    store_bucket,
    store_context,
    store_for,
)
from mini.volume import data_dir_context

log = logging.getLogger(__name__)

T = TypeVar("T")
R = TypeVar("R")

__all__ = ["ModalApparatus", "ModalRecordStore", "ModalMemoStore", "control_dict_name"]

STARTUP_TIMEOUT_SECONDS = 120

# How long an idle container stays warm before Modal stops it. Modal's own default
# is 60 s, billed while idle; our runs rarely need a quick second start, so we use
# the minimum Modal accepts (2–3600). Queued inputs of the same app still reuse a
# container that just finished, since it picks the next one up with no idle gap.
# Override per role or call with `.w(scaledown_window=N)`.
SCALEDOWN_WINDOW_SECONDS = 2


def control_dict_name(name: str) -> str:
    """Name of the control-plane ``modal.Dict`` for experiment *name*.

    Module-level so a client can address the control plane without constructing a ``ModalApparatus`` (e.g. the CLI's other-backend peek on an empty read).
    """
    return f"mini-cp-{name}"


_warned_shared_state = False


def _warn_if_profile_shares_modal_state() -> None:
    """Warn once when a storage profile is active but names no Modal Environment.

    The storage pair is the profile's own, but without a ``modal-environment`` the memo records and Volume are Modal's default Environment — shared with the base configuration. A run of an experiment name that already ran there reads as memoized while its artifacts go to the profile's bucket. Saying so once is the fallback for a profile that hasn't been given an Environment yet; the fix is one key in the profile's table.
    """
    global _warned_shared_state
    profile = active_profile()
    if not profile or modal_environment() or _warned_shared_state:
        return
    _warned_shared_state = True
    log.warning(
        "%s=%r but no modal-environment is configured for it — Modal memo state and Volumes are shared "
        "with the base configuration, so an experiment name that already ran there reads as memoized "
        "while its artifacts go to the %s bucket. Add `modal-environment` to [tool.mini.profiles.%s] "
        "(see the mi-ni skill's storage reference).",
        PROFILE_ENV,
        profile,
        profile,
        profile,
    )


def _modal_auth_error_message() -> str:
    """Build a user-facing message for Modal authentication failures."""
    return "Modal authentication failed. Run ./go auth, then try again."


def _settled_failure(fc: modal.FunctionCall) -> bool:
    """Did *fc*'s input settle in a terminal failure state (never to write its record)?

    The discriminator for ``_is_task_alive``'s ambiguous branch: ``get`` re-raised something that is either a deserialized remote failure (settled — dead) or a local client/transport error (the call may be fine). The call graph reports the input's status directly, so no exception-type guessing; unknown statuses and unreachable graphs stay ``False`` (→ alive, the conservative default).
    """
    from modal.call_graph import InputStatus

    settled = {InputStatus.FAILURE, InputStatus.INIT_FAILURE, InputStatus.TERMINATED, InputStatus.TIMEOUT}
    try:
        graph = fc.get_call_graph()
    except Exception:
        return False  # can't tell (transport error again, most likely) — don't reap on a guess
    return any(inp.status in settled for inp in graph if inp.function_call_id == fc.object_id)


def _app_page_url(app: modal.App) -> str | None:
    """Extract the dashboard URL from a running Modal app.

    The URL comes from the backend via ``RunningApp.app_page_url``, but synchronicity hides ``_running_app`` on the public ``App`` wrapper. Reach through the wrapper to get it.
    """
    # synchronicity stores the underlying _App as the sole entry in __dict__
    inner_values = list(app.__dict__.values())
    if not inner_values:
        return None
    inner_app = inner_values[0]
    running = getattr(inner_app, "_running_app", None)
    if running is None:
        return None
    return running.app_page_url


def skip_in_source(rel: Path) -> bool:
    """Whether the worker mount leaves out *rel*, a path relative to a project package.

    Modal's default keeps only `.py` files, which drops package data (`mini`'s stylesheets and mplstyles, `subline`'s theme), so code that reads one fails on a worker while passing locally. This keeps everything but bytecode and dot-files, which the default also leaves out and which an explicit `ignore` would otherwise let through. The source is mounted at container start rather than baked into a layer, so this changes no image build.
    """
    return rel.suffix == ".pyc" or any(part == "__pycache__" or part.startswith(".") for part in rel.parts)


def make_image() -> modal.Image:
    """Helper to create a Modal image with experiment dependencies.

    Includes the `cuda` dependency group (e.g. `jax[cuda12]`), which is excluded from local installs: locally we run CPU-only, while the remote image gets the CUDA plugin and picks up the GPU when one is attached.
    """
    deps = uv_freeze(all_groups=True, not_groups=["local", "dev"])
    project_deps = project_packages()
    print(f"Creating Modal image with dependencies: Project: {project_deps}")
    return (
        modal.Image.debian_slim()
        .pip_install(*deps)
        .add_local_python_source(*project_deps, ignore=skip_in_source)
    )  # fmt: skip


# The Hugging Face cache tier: one workspace-wide Volume, mounted where HF_HOME
# points, so a multi-stage pipeline's `from_pretrained` pulls a model once — not
# once per container (each container otherwise boots with an empty $HF_HOME).
# HF_HOME puts `hub/` (model/dataset snapshots) there. Xet's transfer cache goes
# to container-local disk instead (HF_XET_CACHE): on the Volume, a 12-byte bucket
# write took 170 s, against 1.8 s with the cache local (2026-12-01), long enough
# for a publish step to hit its timeout. Purely a
# disposable read accelerator, distinct from the artifact Store (durable,
# content-addressed) and the per-experiment Volume (working dir + checkpoints):
# no commit discipline (background commits suffice; a lost write costs one
# re-download), concurrent writers at worst pull the same model twice, and
# deleting the Volume is always safe. Locally this tier doesn't exist —
# ~/.cache/huggingface already persists.
HF_CACHE_VOLUME = "mini-hf-cache"
HF_CACHE_MOUNT = "/hf-cache"
XET_CACHE = "/tmp/hf-xet-cache"

# Container-local root for the worker's HFStore warm cache: deliberately NOT under
# the mounted Volume, where it would be committed alongside results and shadow
# every bucket artifact on paid storage. Ephemeral is correct — the bucket is the
# durable copy, and the cache only needs to outlive the container's own re-reads.
WORKER_STORE_CACHE = Path("/tmp/mini-store-cache")


def _attach_env(fn_kwargs: dict[str, Any]) -> None:
    """Turn the intercepted ``env=`` mapping into a container Secret (in place).

    Env has to be in place *before* the worker process starts: a container is reused across tasks, and a library that reads its env once at init (XLA parses ``XLA_FLAGS`` when the backend comes up) locks in whatever the *first* task on that container saw. Setting it from inside a task is therefore order-dependent — which is why this is a container-level option rather than a hook.

    A Secret is the vehicle Modal gives us, but this channel is **not** for credentials: ``env=`` values are recorded in the task record (see :func:`mini.runs.compute_env`). Pass tokens through ``secrets=`` instead.
    """
    if env := fn_kwargs.pop("env", None):
        fn_kwargs["secrets"] = [*fn_kwargs.get("secrets", []), modal.Secret.from_dict(dict(env))]


def _attach_hf_cache(fn_kwargs: dict[str, Any]) -> None:
    """Mount the shared HF cache Volume and point ``HF_HOME`` at it (in place).

    The env var rides in a Secret rather than on the image so a user-supplied ``.w(image=...)`` still gets it.
    """
    cache = modal.Volume.from_name(HF_CACHE_VOLUME, environment_name=modal_environment(), create_if_missing=True)
    fn_kwargs["volumes"] = {**fn_kwargs.get("volumes", {}), HF_CACHE_MOUNT: cache}
    cache_env: dict[str, str | None] = {"HF_HOME": HF_CACHE_MOUNT, "HF_XET_CACHE": XET_CACHE}
    fn_kwargs["secrets"] = [*fn_kwargs.get("secrets", []), modal.Secret.from_dict(cache_env)]


# ---------------------------------------------------------------------------
# Memoized-orchestration backend (control plane = modal.Dict, I/O plane = Volume)
# ---------------------------------------------------------------------------


class ModalRecordStore(RecordStore):
    """``RecordStore`` backed by a named ``modal.Dict``.

    The Dict is readable/writable from the client with no remote function and no commit (Redis-backed), so polling never spins up compute. The same named Dict is opened by the remote worker to write back state/metrics. Records are tiny and last-writer-wins, so a Dict value per key is the natural fit.
    """

    def __init__(self, d: Any):
        # *d* is a ``modal.Dict`` (or any get/keys/__setitem__ mapping — a plain
        # dict for tests). Injected rather than opened here so the store is
        # testable without the network; use ``from_name`` for the real thing.
        self._d = d

    @classmethod
    def from_name(cls, name: str) -> ModalRecordStore:
        """The control plane named *name*, in the profile's Modal Environment (see :func:`~mini.store.modal_environment`)."""
        return cls(modal.Dict.from_name(name, environment_name=modal_environment(), create_if_missing=True))

    def read(self, key: str) -> dict[str, Any] | None:
        return self._d.get(key)

    def write(self, key: str, record: dict[str, Any]) -> None:
        self._d[key] = record

    def merge(self, key: str, fields: dict[str, Any]) -> None:
        cur = self._d.get(key) or {}
        cur.update(fields)
        self._d[key] = cur

    def keys(self) -> list[str]:
        return list(self._d.keys())

    def delete(self, key: str) -> None:
        try:
            self._d.pop(key)
        except KeyError:
            pass

    def write_if(self, key: str, record: dict[str, Any], gen: str | None) -> bool:
        """Gen-fenced write; the *first claim of a fresh key* is exact on Modal.

        ``modal.Dict`` has no compare-and-swap, but it does have insert-if-absent (``put(..., skip_if_exists=True)``) — which is exactly the shape of the double-spawn race two tickers run when they both classify a never-run key as launchable (``gen=None``, no record). Claiming through it makes that race lose atomically. The other transitions — re-claiming a reset record (present but unclaimed) or superseding gen *x* — have no matching primitive, so they stay read-check-write with a tiny window.
        """
        if gen is None and (put := getattr(self._d, "put", None)) is not None:
            if put(key, record, skip_if_exists=True):
                return True
            cur = self.read(key)
            if cur is None or cur.get("gen") is not None:
                return False  # claimed (or deleted and re-claimed) in between — lose
            # Present but unclaimed (a reset record awaiting re-run): the insert
            # can't take it, so fall through to the read-check-write path below.
        return super().write_if(key, record, gen)

    def merge_if(self, key: str, fields: dict[str, Any], gen: str | None) -> bool:
        """Gen-fenced merge in one read and one write, rather than the base's three.

        The inherited version reads to check the fence, then calls ``merge``, which reads *again* for something to merge onto. Locally that's free under the store lock; here each step is a network round-trip, and this is the hottest write in the system — every progress update from every worker lands through it. One read serves both purposes.

        The saved round-trip isn't the only gain: it also halves the gap between checking the fence and acting on it (one write, not a read plus a write), so a superseded worker has less room to land a merge it no longer owns.

        Not atomic, and can't be made so here. ``put(skip_if_exists=)`` — the primitive ``write_if`` uses — arbitrates who *creates* a key, not who replaces a value; compare-and-swap on top of it means a lock, at 4+ round-trips on the hottest write in the system, and no per-key TTL to release one a dead worker still holds. For progress fields the residual race is cosmetic (the next update overwrites them); the terminal write is the one that matters, and that's better handled on the read side — see todo-eng.
        """
        cur = self._d.get(key)
        if (cur or {}).get("gen") != gen:
            return False
        self._d[key] = (cur or {}) | fields
        return True


class ModalMemoStore(MemoStore):
    """A ``MemoStore`` whose records live in a ``modal.Dict`` and whose results are read back from the Modal Volume (the remote worker writes them there and commits). Only the I/O-plane *reads* differ from the local store — the remote worker, with the Volume mounted, writes through a plain ``MemoStore``."""

    def __init__(self, volume: ModalVolume, records: RecordStore):
        super().__init__(volume.path, records=records)
        self._volume = volume

    def _read_volume_bytes(self, rel: str) -> bytes:
        # Client-side reads already reflect the worker's committed writes;
        # ``reload()`` is only valid inside a running function, not here.
        return b"".join(self._volume._modal_volume.read_file(rel))

    def result(self, key: str) -> Any:
        gen = self._gen(key)
        name = f"result-{gen}.pkl" if gen else "result.pkl"
        return cloudpickle.loads(self._read_volume_bytes(f"_memo/{key}/{name}"))

    def error(self, key: str) -> str:
        gen = self._gen(key)
        for name in dict.fromkeys((f"error-{gen}.txt" if gen else "error.txt", "error.txt")):
            try:
                return self._read_volume_bytes(f"_memo/{key}/{name}").decode()
            except FileNotFoundError, modal.exception.NotFoundError:
                continue
        return "(no logs)"

    def sysmetrics(self, key: str) -> list[dict[str, Any]]:
        from mini._sysmetrics import read_rows

        try:
            return read_rows(
                self._read_volume_bytes(f"_memo/{key}/{self.sysmetrics_path(key, self._gen(key)).name}").decode()
            )
        except FileNotFoundError, modal.exception.NotFoundError:
            return []

    def result_artifacts(self, key: str) -> list[str] | None:
        gen = self._gen(key)
        name = f"result-{gen}.artifacts.json" if gen else "result.artifacts.json"
        try:
            return json.loads(self._read_volume_bytes(f"_memo/{key}/{name}"))
        except FileNotFoundError, modal.exception.NotFoundError:
            return None  # pre-sidecar record: only unpickling the result reveals its refs


class ModalVolumeStore(Store):
    """Client-side artifact :class:`~mini.store.Store` that reads blobs off the Volume.

    The remote worker writes the CAS *under* the mounted Volume (``store/cas/ab/<sha>``) and commits it; this reads those blobs back from the client (a report, or ``ctx.run`` resolving a handle into the next step) with no running function, caching each blob into a local :class:`~mini.store.LocalStore` so a re-read is free. Read-only: producing artifacts happens *in* a step (on the worker), and a report that wants to publish a Modal-produced asset resolves it here, then ``put``/``publish``es through the local project store.
    """

    def __init__(self, volume: ModalVolume, cache: Any):
        self._volume = volume
        self._cache = cache  # a LocalStore checkout cache (warm copies, keyed by sha)

    def _read_volume_bytes(self, rel: str) -> bytes:
        return b"".join(self._volume._modal_volume.read_file(rel))

    def has(self, sha256: str) -> bool:
        if self._cache.has(sha256):
            return True
        try:
            self._read_volume_bytes(f"store/{_cas_key(sha256)}")
            return True
        except FileNotFoundError, modal.exception.NotFoundError:
            return False

    def _read_blob(self, sha256: str, dest: Path) -> None:
        import shutil

        blob = self._cache._blob_path(sha256)
        if not blob.exists():  # pull once into the warm cache, then serve locally
            data = self._read_volume_bytes(f"store/{_cas_key(sha256)}")
            blob.parent.mkdir(parents=True, exist_ok=True)
            tmp = blob.with_name(f"{sha256}.tmp")
            tmp.write_bytes(data)
            tmp.replace(blob)
        shutil.copyfile(blob, dest)

    def _read_ref(self, name: str) -> str | None:
        try:
            return self._read_volume_bytes(f"store/refs/{name}.json").decode()
        except FileNotFoundError, modal.exception.NotFoundError:
            return None

    def _write_blob(self, sha256: str, src: Path) -> None:
        raise NotImplementedError("ModalVolumeStore is read-only on the client; put() runs inside a step")

    def _write_ref(self, name: str, payload: str) -> None:
        raise NotImplementedError("ModalVolumeStore is read-only on the client; set_ref() runs inside a step")

    def publish(self, art: Artifact, path: str) -> str:
        raise NotImplementedError(
            "publish a Modal-produced asset by resolving it (get) into a local path, "
            "then put()/publish() through the local project store"
        )


def _hf_store_secret() -> modal.Secret | None:
    """A Modal Secret carrying the HF bucket config into the worker, if configured.

    When a bucket is configured (``[tool.mini] store-bucket`` or the env override) and a token is available, forward both into the remote container's env so the worker's ``store_for`` resolves to the shared bucket. Absent either, the worker falls back to the Volume-backed store.
    """
    bucket = store_bucket()
    if not bucket:
        return None
    token = _hf_token()  # env, or the cached `hf auth login`
    if not token:
        return None
    env: dict[str, str | None] = {STORE_BUCKET_ENV: bucket, "HF_TOKEN": token}
    if repo := publish_repo():  # so an in-step publish() targets the same tier as the driver
        env[PUBLISH_REPO_ENV] = repo
    if profile := active_profile():  # and anything the worker resolves from config reads the driver's profile
        env[PROFILE_ENV] = profile
    return modal.Secret.from_dict(env)


def _modal_task_entry(
    blob: bytes,
    key: str,
    gen: str,
    dict_name: str,
    volume_name: str,
    mount_point: str,
    watchdog_s: float | None = None,
    watchdog_grace_s: float | None = None,
) -> None:
    """Remote entry: run one memoized call on Modal and persist its result/state.

    Mirrors the local subprocess worker (``mini._taskworker``) but reads the call from the ``spawn`` argument (not disk), writes records to the ``modal.Dict``, and commits the Volume before flipping the record to a settled state.
    """
    import cloudpickle as _cp
    import modal as _modal

    from mini._taskworker import execute_task
    from mini.compile_cache import ModalBackend
    from mini.memo import MemoStore
    from mini.modal_apparatus import WORKER_STORE_CACHE, ModalRecordStore
    from mini.store import store_for

    fn, args, hooks = _cp.loads(blob)
    store = MemoStore(Path(mount_point), records=ModalRecordStore.from_name(dict_name))
    volume = _modal.Volume.from_name(volume_name, environment_name=modal_environment())
    # With MINI_STORE_BUCKET set (passed in via a Modal Secret), put/get hit the
    # shared HF bucket — so another experiment, local or remote, reads these bytes
    # back with no shared Volume; the warm cache goes to container-local disk, not
    # the committed Volume (see WORKER_STORE_CACHE). Otherwise the CAS rides
    # *under* the mounted Volume (committed with the result), per-experiment until
    # #22's project Volume.
    artifacts = store_for(Path(mount_point) / "store", cache_root=WORKER_STORE_CACHE)
    # The Volume is named after the experiment (the mount point isn't), so it
    # carries the experiment identity for ref provenance.
    execute_task(
        store,
        key,
        fn,
        args,
        hooks,
        commit=volume.commit,
        artifacts=artifacts,
        gen=gen,
        experiment=volume_name,
        watchdog_s=watchdog_s,
        watchdog_grace_s=watchdog_grace_s,
        compile_backend=lambda: ModalBackend.from_names(modal_environment()),
    )


_UNSAFE_NAME = re.compile(r"[^A-Za-z0-9._-]")


def _worker_fn_name(fn: Callable) -> str:
    """A Modal-safe display name for the worker that will run *fn*.

    One generic entry (:func:`_modal_task_entry`) dispatches a cloudpickled call, so without this every task shows up as that one name on the Modal dashboard. Registering the entry under ``<fn-name>-<hash>`` surfaces the *actual* task function instead, with a short stable hash of its module+qualname appended so two distinct functions that happen to share a ``__name__`` don't collide — Modal silently overrides a name clash rather than erroring, which would hide one behind the other.
    """
    base = _UNSAFE_NAME.sub("-", getattr(fn, "__name__", None) or "task")[:48] or "task"
    ident = f"{getattr(fn, '__module__', '')}.{getattr(fn, '__qualname__', base)}"
    return f"{base}-{hashlib.blake2b(ident.encode(), digest_size=3).hexdigest()}"


def _record_app_id(store: MemoStore, app_id: str) -> None:
    """Append a Modal app-instance id to the run's meta (dedup), for cost attribution.

    Each detached ``app.run()`` is a fresh ephemeral app instance with its own id; a multi-wake run accumulates several. Recording them lets :func:`query_cost` reconcile this run's exact Modal billing after the fact (billing lags the run).
    """
    ids = list(store.meta().get("modal_app_ids") or [])
    if app_id not in ids:
        store.set_meta(modal_app_ids=[*ids, app_id])


def query_cost(app_ids: list[str], since_epoch: float | None = None) -> dict[str, Any]:
    """Reconcile Modal cost for the given app-instance ids from the billing API.

    Modal bills per object (App) at daily resolution and the data lags the run, so this is a *post-run* query: sum the cost of every billing interval whose ``object_id`` is one of *app_ids*, plus a per-resource breakdown (CPU / Memory / each GPU type). *since_epoch* bounds the report window (defaulting to ~30 days back), clamped to Modal's 31-day hard limit for daily reports — so a very old run reports its most recent 31 days rather than erroring. Costs are :class:`~decimal.Decimal`.
    """
    from datetime import datetime, timedelta, timezone

    wanted = set(app_ids)
    end = datetime.now(timezone.utc) + timedelta(days=1)  # a day of slack past "now"
    earliest = end - timedelta(days=31)  # daily reports can't span more than 31 days
    if since_epoch:
        start = max(earliest, datetime.fromtimestamp(since_epoch, timezone.utc) - timedelta(days=1))
    else:
        start = end - timedelta(days=30)
    report = modal.Workspace.from_context().billing.report(start=start, end=end, resolution="d")
    return {**_aggregate_cost(report, wanted), "app_ids": list(app_ids)}


def _aggregate_cost(items: Iterable[Any], wanted: set[str]) -> dict[str, Any]:
    """Sum billing *items* whose ``object_id`` is in *wanted* into a total + per-resource breakdown."""
    from decimal import Decimal

    total = Decimal(0)
    by_resource: dict[str, Decimal] = {}
    intervals = 0
    for item in items:
        if item.object_id not in wanted:
            continue
        intervals += 1
        total += item.cost
        for resource, cost in item.cost_by_resource.items():
            by_resource[resource] = by_resource.get(resource, Decimal(0)) + cost
    return {"total": total, "by_resource": by_resource, "intervals": intervals}


class ModalApparatus(Apparatus[ModalVolume]):
    """
    Run functions on Modal.

    Usage::

        app = ModalApparatus("my-experiment").w(gpu="T4", timeout=3600)
        results = list(app.map(train, configs))
    """

    app: modal.App

    def __init__(self, app: modal.App | str):
        ensure_grpc_trusts_system_ca()  # work behind TLS-inspecting proxies (see mini._tls)
        if isinstance(app, str):
            name = app
            self.app = modal.App(name)
        else:
            if not app.name:
                raise ValueError("ModalApparatus requires a named modal.App")
            name = app.name
            self.app = app
        self.modal_fn_kwargs: dict[str, Any] = {
            # Don't let Modal silently retry failures — surface them immediately.
            "retries": 0,
            # Stop idle containers quickly rather than keep them warm (and billed).
            "scaledown_window": SCALEDOWN_WINDOW_SECONDS,
        }
        # `max_containers` is deliberately *not* a global default: the detached memo
        # path wants to fan out (unbounded unless `--max-containers`/`.w()` caps it),
        # while the blocking `amap` path defaults to 1 — applied in `_build_modal_fn`.
        self._before_hooks: list[Callable[[], Any]] = []
        self._volume: ModalVolume | None = ModalVolume(name)
        # One registered worker per distinct task-fn *display name* (see
        # ``_worker_fn_name``), so the Modal dashboard names each task usefully.
        self._memo_fns: dict[str, modal.Function] = {}
        self._image: modal.Image | None = None  # lazily built default; see _ensure_image
        _warn_if_profile_shares_modal_state()

    def __str__(self) -> str:
        return f'Modal apparatus "{self.app.name}"'

    def clone(self) -> ModalApparatus:
        new_app = ModalApparatus(self.app)
        new_app.modal_fn_kwargs = self.modal_fn_kwargs.copy()
        new_app._before_hooks = self._before_hooks[:]
        new_app._volume = self._volume
        new_app._image = self._image  # carry the cached image so a clone doesn't rebuild
        return new_app

    def _ensure_image(self) -> modal.Image:
        """The image for remote functions: a user override via ``.w(image=)`` if present, else the project default, built once and cached.

        Deferred (not built in ``__init__``) so read-only commands — ``status`` / ``results`` / ``cancel``, which only touch the ``modal.Dict`` and Volume — never run ``make_image`` (no ``uv`` freeze, no "Creating Modal image" noise).
        """
        if "image" in self.modal_fn_kwargs:
            return self.modal_fn_kwargs["image"]
        if self._image is None:
            self._image = make_image()
        return self._image

    @property
    def _dict_name(self) -> str:
        """Name of the control-plane ``modal.Dict`` for this experiment."""
        assert self.app.name  # guaranteed by __init__ (a named App is required)
        return control_dict_name(self.app.name)

    def w(self, **kwargs: Any) -> ModalApparatus:
        """
        Return a new apparatus with additional Modal function kwargs merged in.

        These kwargs are passed to the ``@app.function()`` decorator when mapping, and can be used to specify things like GPU requirements or timeouts. A few are intercepted by mini rather than passed to Modal: ``startup_timeout`` (a client-side wait), ``watchdog`` (seconds without step progress before the worker aborts itself — the backend-agnostic wedge guard, see :mod:`mini._watchdog`), ``watchdog_grace`` (the looser threshold until the first emission, covering one-off setup) and ``env`` (container environment, see :func:`_attach_env`).

        ``env`` *merges* key by key, so a role can add one variable without restating the project-wide defaults; every other option replaces.
        """
        new_app = self.clone()
        env = {**self.modal_fn_kwargs.get("env", {}), **kwargs.get("env", {})}
        new_app.modal_fn_kwargs = {**self.modal_fn_kwargs, **kwargs} | ({"env": env} if env else {})
        return new_app

    @override
    def before_each(self, hook: Callable[[], Any]) -> ModalApparatus:
        new_app = self.clone()
        new_app._before_hooks = self._before_hooks + [hook]
        return new_app

    # -- Memoized orchestration (detached) ------------------------------------

    @override
    def memo_store(self) -> MemoStore:
        return ModalMemoStore(self.volume, ModalRecordStore.from_name(self._dict_name))

    @override
    def gc_io(self, store: MemoStore) -> GcIO:
        from mini.gc import ModalGcIO

        return ModalGcIO(self.volume._modal_volume)

    @override
    def store(self) -> Store:
        """The artifact store for reads on the client (reports, ``ctx`` resolves).

        With a bucket configured *and* a token available, that's the shared HF bucket the worker wrote to — so artifacts read back the same everywhere, no Volume needed. Otherwise it's a read-through over this experiment's Modal Volume, warm-caching into a local checkout (``.mini/store-cache/<app>``). The token gate mirrors ``_hf_store_secret``: with no token the worker writes to the Volume, so the client must read from there too (not an empty bucket).
        """
        if store_bucket() and _hf_token():
            return store_for(experiments_root() / "store")
        assert self.app.name  # guaranteed by __init__ (a named App is required)
        cache = LocalStore(experiments_root() / "store-cache" / self.app.name)
        return ModalVolumeStore(self.volume, cache)

    def _memo_worker(self, fn: Callable) -> modal.Function:
        """Register (once per display name) and return the remote worker for *fn*.

        The body is always the generic :func:`_modal_task_entry` (each spawned call carries its own cloudpickled call), but it's registered under *fn*'s display name (:func:`_worker_fn_name`) so the dashboard names the task — one registration per distinct task fn, cached. The Volume is mounted so the worker writes results to the same path the client reads back from.

        A detached sweep should parallelise, so there's *no* ``max_containers`` default here — it's unbounded unless the caller sets one (``--max-containers`` / ``.w(max_containers=N)``), which now passes through to cap concurrency/cost. Only ``startup_timeout`` (a client-side knob, not a ``@function`` kwarg), ``watchdog``/``watchdog_grace`` (mini's, ride the spawn args instead) and ``name`` (we set it) are dropped.
        """
        name = _worker_fn_name(fn)
        if name not in self._memo_fns:
            drop = {"startup_timeout", "watchdog", "watchdog_grace", "name"}
            fn_kwargs = {k: v for k, v in self.modal_fn_kwargs.items() if k not in drop}
            fn_kwargs["image"] = self._ensure_image()
            if isinstance(self._volume, ModalVolume):
                fn_kwargs["volumes"] = {
                    **fn_kwargs.get("volumes", {}),
                    str(self._volume.path): self._volume._modal_volume,
                }
            if secret := _hf_store_secret():  # forward HF bucket creds so put/get hit the shared store
                fn_kwargs["secrets"] = [*fn_kwargs.get("secrets", []), secret]
            _attach_env(fn_kwargs)  # container-level env (e.g. XLA_FLAGS), in place before the worker starts
            _attach_hf_cache(fn_kwargs)  # shared HF_HOME, so from_pretrained caches across containers
            self._memo_fns[name] = self.app.function(serialized=True, name=name, **fn_kwargs)(_modal_task_entry)
        return self._memo_fns[name]

    @override
    def spawn_tasks(self, store: MemoStore, batch: list[tuple[str, str, Callable, tuple, list]]) -> None:
        dict_name, volume_name, mount_point = self._dict_name, self.app.name, str(self.volume.path)
        # Register a worker per distinct task fn *before* opening the run context, so
        # each shows on the dashboard under its own name. A ``map`` batch shares one
        # fn (one registration); a mixed batch registers each once.
        workers = {key: self._memo_worker(fn) for key, gen, fn, args, hooks in batch}
        # One detached app context for the whole batch (the cost we batch away is
        # app setup/registration, not the per-task spawn), then one ``spawn`` per
        # task. Unlike ``spawn_map`` — which returns None on Modal 1.3.x — ``spawn``
        # yields a FunctionCall id per task, recorded immediately so a launch
        # failure is diagnosable (cross-check via FunctionCall.from_id, find logs
        # on the dashboard) even before the worker writes its first heartbeat.
        # max_containers is dropped in ``_memo_worker``, so the tasks parallelise.
        fc_ids: dict[str, tuple[str, str]] = {}
        app_id: str | None = None
        watchdog_s = self.modal_fn_kwargs.get("watchdog")
        watchdog_grace_s = self.modal_fn_kwargs.get("watchdog_grace")
        with self.app.run(detach=True, environment_name=modal_environment()):
            # the ephemeral app instance, for cost attribution
            app_id = cast(str | None, getattr(self.app, "app_id", None))
            for key, gen, fn, args, hooks in batch:
                blob = cloudpickle.dumps((fn, args, hooks))
                fc = workers[key].spawn(
                    blob, key, gen, dict_name, volume_name, mount_point, watchdog_s, watchdog_grace_s
                )
                fc_ids[key] = (gen, fc.object_id)
        now = time.time()
        # The role's task timeout rides on the record: it's what a projected
        # finish time has to be judged against, and only the launching client
        # knows it (see `_timeout_projection` in the CLI).
        timeout_s = self.modal_fn_kwargs.get("timeout")
        for key, (gen, fc_id) in fc_ids.items():
            store.update_if(key, gen, fc_id=fc_id, heartbeat_at=now, timeout_s=timeout_s)
        if app_id:  # record the app id so `mini cost` can attribute Modal billing to this run
            _record_app_id(store, app_id)

    @override
    def _stop_task(self, rec: dict[str, Any]) -> None:
        """Cancel the task's Modal ``FunctionCall`` by its recorded id."""
        from contextlib import suppress

        if fc_id := rec.get("fc_id"):
            with suppress(Exception):  # already finished / unknown id
                modal.FunctionCall.from_id(fc_id).cancel()

    @override
    def _is_task_alive(self, rec: dict[str, Any], store: MemoStore) -> bool:
        """Probe the task's ``FunctionCall`` for liveness (for ``reap_dead``).

        ``get(timeout=0)`` polls without waiting. The key invariant: the worker never lets a task exception escape — it writes the record (FAILED) and returns normally (``mini._taskworker.execute_task``). So a *settled* failure raised out of ``get`` means the call died at the infra level and will never settle its record (#20):

        - poll came up empty → running/queued → alive. Modal raises the *builtin* ``TimeoutError`` here (``modal._functions.poll_function``), verified live on modal 1.5.1;
        - ``FunctionTimeoutError`` → Modal killed the worker at the function timeout → dead;
        - ``InternalFailure`` → the input settled as an infra failure (a status the call graph can't represent, so it's named here) → dead;
        - ``OutputExpiredError`` / ``NotFoundError`` → the call is gone → dead;
        - a normal return → completed; the record settles on its own → alive;
        - anything else is ambiguous — a settled remote failure re-raised from the output (arbitrary deserialized type), or a client/transport blip. Cross-check the input's status via :func:`_settled_failure` instead of guessing from exception types; when even that can't tell, stay conservative (alive): a false "dead" would mark a live GPU task FAILED, and a retry would double-spawn it.

        Catch order matters: ``FunctionTimeoutError`` and ``OutputExpiredError`` both subclass ``modal.exception.TimeoutError``, so the dead arms come before the timeout arm — the pre-#20 probe caught modal's ``TimeoutError`` first, which is exactly how settled timeouts read alive forever. (Both timeout bases share one alive arm so a healthy task never pays the cross-check RPC on a routine poll.)
        """
        fc_id = rec.get("fc_id")
        if not fc_id:
            return True  # not launched on Modal yet — nothing to probe
        from modal.exception import FunctionTimeoutError, InternalFailure, NotFoundError, OutputExpiredError
        from modal.exception import TimeoutError as ModalTimeout

        fc = modal.FunctionCall.from_id(fc_id)
        try:
            fc.get(timeout=0)
        except FunctionTimeoutError, InternalFailure:
            return False  # settled failure at the infra level — the record will never be written
        except OutputExpiredError, NotFoundError:
            return False  # the call is gone — it will never settle the record
        except TimeoutError, ModalTimeout:  # the builtin (poll-empty on 1.5.1) and modal's own
            return True  # output not ready, input still unfinished → running/queued
        except Exception:
            return not _settled_failure(fc)
        return True  # completed and returned → the record settles on its own

    @override
    async def amap(
        self,
        fn: Callable[..., R],
        *iterables: Iterable[Any],
        kwargs: dict[str, Any] | None = None,
    ):
        try:
            async for result in self._amap(fn, *iterables, kwargs=kwargs):
                yield result
        except modal.exception.AuthError:
            log.debug("Modal authentication failed", exc_info=True)
            raise RuntimeError(_modal_auth_error_message()) from None

    async def _amap(
        self,
        fn: Callable[..., R],
        *iterables: Iterable[Any],
        kwargs: dict[str, Any] | None = None,
    ):
        # TODO: support lazy iterables
        iterables_lists: list[list] = [list(it) for it in iterables]
        n = len(iterables_lists[0]) if iterables_lists else 0
        if n == 0:
            return

        log.info("Running %d jobs on Modal", n)
        run_id = secrets.token_hex(4)

        image: modal.Image = self._ensure_image()
        with modal.enable_output():
            async with self.app.run(environment_name=modal_environment()):
                await image.build.aio(self.app)

        async with modal.Queue.ephemeral() as progress_queue:
            display = RichProgressDisplay(total_jobs=n, queue=ModalQueue(progress_queue))
            modal_fn, startup_timeout = self._build_modal_fn(
                fn,
                run_id,
                display,
                kwargs=kwargs,
            )

            async with display, self.app.run(environment_name=modal_environment()):
                if url := _app_page_url(self.app):
                    print(f"View app at {url}")
                async with _startup_watchdog(display, startup_timeout):
                    async for result in modal_fn.map.aio(count(), *iterables_lists):
                        yield result

    def _build_modal_fn(
        self,
        fn: Callable[..., R],
        run_id: str,
        display: RichProgressDisplay,
        kwargs: dict[str, Any] | None = None,
    ) -> tuple[modal.Function, float]:
        """Wrap *fn* for Modal and register it with the app.

        Return ``(modal_function, startup_timeout)``.
        """
        # The blocking/interactive path defaults to one container (the memo path is
        # unbounded); set it here now that it's no longer a global default.
        max_containers = self.modal_fn_kwargs.get("max_containers", 1)
        emission_interval = max_containers / 10.0
        wrapped_fn = _wrap_for_modal(
            fn,
            self._before_hooks,
            run_id,
            queue=display.queue,
            kwargs=kwargs or {},
            emission_interval=emission_interval,
            data_dir=self._volume.path if self._volume is not None else None,
            commit_volume=(self._volume._modal_volume if isinstance(self._volume, ModalVolume) else None),
        )
        fn_kwargs: dict[str, Any] = {**self.modal_fn_kwargs}
        fn_kwargs.setdefault("max_containers", 1)  # interactive default; memo path stays unbounded
        fn_kwargs["image"] = self._ensure_image()
        startup_timeout: float = cast(float, fn_kwargs.pop("startup_timeout", STARTUP_TIMEOUT_SECONDS))
        if isinstance(self._volume, ModalVolume):
            volumes = fn_kwargs.get("volumes", {})
            fn_kwargs["volumes"] = {
                **volumes,
                str(self._volume.path): self._volume._modal_volume,
            }
        if secret := _hf_store_secret():  # forward HF bucket creds so put/get hit the shared store
            fn_kwargs["secrets"] = [*fn_kwargs.get("secrets", []), secret]
        _attach_env(fn_kwargs)  # container-level env (e.g. XLA_FLAGS), in place before the worker starts
        _attach_hf_cache(fn_kwargs)  # shared HF_HOME, so from_pretrained caches across containers
        modal_fn = self.app.function(serialized=True, **fn_kwargs)(wrapped_fn)
        return modal_fn, startup_timeout


@asynccontextmanager
async def _startup_watchdog(
    display: RichProgressDisplay,
    timeout_seconds: float,
) -> AsyncGenerator[None]:
    """Raise if no remote container checks in within *timeout_seconds*.

    Once the display receives any message (set via ``display._any_message``), the deadline is cancelled and the body runs without a time limit.
    """
    try:
        async with asyncio.timeout(timeout_seconds) as scope:

            async def _cancel_on_first_message() -> None:
                await asyncio.to_thread(
                    display._any_message.wait,
                    timeout_seconds + 10,
                )
                scope.reschedule(None)

            watcher = asyncio.create_task(_cancel_on_first_message())
            try:
                yield
            finally:
                watcher.cancel()
    except TimeoutError:
        raise RuntimeError(
            f"No containers started within {timeout_seconds}s. "
            "Containers may be crash-looping — "
            "check the Modal dashboard for logs."
        ) from None


def _wrap_for_modal(
    fn: Callable[..., R],
    hooks: list[Callable[[], None]],
    run_id: str,
    queue: QueueLike[ProgressMessage],
    kwargs: dict[str, Any],
    emission_interval: float,
    data_dir: Path | None,
    commit_volume: modal.Volume | None = None,
) -> Callable[..., R]:
    @wraps(fn)
    def wrapped_fn(index: int, *args) -> R:
        # Signal that this container started successfully. Emitted directly
        # (not via the debouncer) so the caller-side watchdog sees it ASAP.
        queue.put(
            ProgressMessage(
                run_id=run_id,
                job_id=str(index),
                step=0,
                total=0,
                message="started",
            )
        )
        dir_ctx = data_dir_context(data_dir) if data_dir is not None else nullcontext()
        # Build the store remotely (this fn is serialized): the CAS rides under the
        # mounted Volume, whose parent isn't shared remotely — so no store_root_for.
        # The bucket path's warm cache stays off the committed Volume (WORKER_STORE_CACHE).
        store_ctx = (
            store_context(store_for(data_dir / "store", cache_root=WORKER_STORE_CACHE))
            if data_dir is not None
            else nullcontext()
        )
        with (
            progress_context(run_id, str(index), queue=queue, emission_interval=emission_interval),
            dir_ctx,
            store_ctx,
        ):
            for hook in reversed(hooks):
                hook()
            result = fn(*args, **kwargs)
            if commit_volume is not None:
                commit_volume.commit()
            return result

    # Give the wrapper a unique name so that repeated submissions of the same
    # function on a single App don't trigger Modal's name-collision warning.
    wrapped_fn.__name__ = f"{wrapped_fn.__name__}_{run_id}"
    wrapped_fn.__qualname__ = f"{wrapped_fn.__qualname__}_{run_id}"

    return wrapped_fn
