import queue
import threading
from collections.abc import Iterator
from pathlib import Path

import equinox as eqx
import jax.numpy as jnp
import jax.random as jr
import numpy as np

from experiment.compute.data_pipelines import load_data
from experiment.compute.model import save_checkpoint
from experiment.config import TrainingConfig
from experiment.data.batches import batches_per_epoch, sample_batches, split_data
from experiment.model import LanguageModel, build_model
from experiment.training.loop import eval_step, make_scanned_train_step
from experiment.training.metrics import TrainingMetrics
from experiment.training.optimizer import configure_optimizer
from experiment.training.scheduler import configure_schedule
from mini.progress import emit_progress


SCAN_STEPS = 16
"""Training steps per dispatch (`make_scanned_train_step`)."""


def _dispatch_sizes(epoch_length: int) -> list[int]:
    """The steps in each dispatch of an epoch: `SCAN_STEPS` at a time, and what's left at the end."""
    return [min(SCAN_STEPS, epoch_length - done) for done in range(0, epoch_length, SCAN_STEPS)]


def _draw_stacked(batches: Iterator[tuple[np.ndarray, np.ndarray]], n: int) -> tuple[np.ndarray, np.ndarray]:
    """The next *n* batches, stacked along a leading step axis and padded to `SCAN_STEPS` with copies of the last."""
    chunk = [next(batches) for _ in range(n)]
    chunk += [chunk[-1]] * (SCAN_STEPS - n)
    return np.stack([x for x, _ in chunk]), np.stack([y for _, y in chunk])


class _Prefetch:
    """Draws an epoch's dispatches of batches on a thread of its own, at most *depth* ahead of the training loop.

    The call that dispatches a scan returns only near the end of the card's work, so batches drawn on the training thread between dispatches leave the card idle (about a third of a step on an L40S, in z0u/sca2's profile). On a thread of their own they are drawn while the dispatch runs. The sampler is the only user of the run's random stream until `join`, so the draws are those of a loop that draws in line.
    """

    def __init__(self, batches: Iterator[tuple[np.ndarray, np.ndarray]], sizes: list[int], depth: int = 2):
        self._queue: queue.Queue = queue.Queue(maxsize=depth)
        self._thread = threading.Thread(target=self._run, args=(batches, sizes), daemon=True, name="batch-prefetch")
        self._thread.start()

    def _run(self, batches: Iterator[tuple[np.ndarray, np.ndarray]], sizes: list[int]) -> None:
        try:
            for n in sizes:
                self._queue.put((True, _draw_stacked(batches, n)))
        except BaseException as e:  # handed to the loop, which raises it in its own thread
            self._queue.put((False, e))

    def get(self) -> tuple[np.ndarray, np.ndarray]:
        ok, value = self._queue.get()
        if not ok:
            raise value
        return value

    def join(self) -> None:
        self._thread.join()


def train_model(
    config: TrainingConfig,
    data_dir: Path,
    checkpoint_every: int | None = None,
) -> tuple[LanguageModel, list[TrainingMetrics]]:
    """Train a model and return it with per-epoch metrics.

    Args:
        config: Full training configuration.
        data_dir: Directory for loading data and saving checkpoints.
        checkpoint_every: Save a checkpoint every N epochs. None = only at the end.
    """
    data, metadata = load_data(data_dir)
    assert metadata.tokenizer_config.vocab_size <= config.model.vocab_size, "Vocab size mismatch"

    model_key, dropout_key = jr.split(jr.key(config.seed))
    model = build_model(config.model, key=model_key)
    rng = np.random.default_rng(config.seed)

    train_data, val_data = split_data(data, config.data.train_split)
    epoch_length = batches_per_epoch(len(train_data), config.data, config.model)
    val_length = batches_per_epoch(len(val_data), config.data, config.model, oversample=1)

    if checkpoint_every is None:
        checkpoint_every = max(1, config.scheduler.epochs // 50)

    schedule = configure_schedule(config.scheduler, config.optimizer.learning_rate, epoch_length)
    optimizer = configure_optimizer(model, config.optimizer, config.optimizer.learning_rate)
    opt_state = optimizer.init(eqx.filter(model, eqx.is_inexact_array))
    train_steps = make_scanned_train_step(optimizer, SCAN_STEPS)
    sizes = _dispatch_sizes(epoch_length)

    total_steps = config.scheduler.epochs * epoch_length
    # Each step's learning rate, computed here and handed to the step as an input, so that runs with different
    # schedules (an LR sweep) share one compiled program. Padded by a dispatch for the last one's idle steps.
    learning_rates = np.asarray(schedule(jnp.arange(total_steps + SCAN_STEPS)), np.float32)
    tokens_per_epoch = epoch_length * config.data.batch_size * config.model.block_size
    all_metrics: list[TrainingMetrics] = []
    step = 0

    for epoch in range(config.scheduler.epochs):
        batches = sample_batches(train_data, config.data, config.model, epoch_length, rng)
        drawn = _Prefetch(batches, sizes)
        for n in sizes:
            xs, ys = drawn.get()
            step_keys = []
            for _ in range(n):
                dropout_key, step_key = jr.split(dropout_key)
                step_keys.append(step_key)
            step_keys += [step_keys[-1]] * (SCAN_STEPS - n)
            model, opt_state, losses = train_steps(
                model,
                opt_state,
                xs,
                ys,
                jnp.stack(step_keys),
                learning_rates[step : step + SCAN_STEPS],
                np.arange(SCAN_STEPS) < n,
            )
            step += n
            emit_progress(step, total_steps, message=f"loss={float(losses[n - 1]):.4f}")
        drawn.join()

        val_losses = [
            float(eval_step(model, jnp.asarray(x), jnp.asarray(y)))
            for x, y in sample_batches(val_data, config.data, config.model, val_length, rng)
        ]
        metrics = TrainingMetrics(
            epoch=epoch,
            learning_rate=float(learning_rates[step]),
            val_loss=float(np.mean(val_losses)),
            training_tokens=(epoch + 1) * tokens_per_epoch,
        )
        all_metrics.append(metrics)

        if epoch > 0 and epoch % checkpoint_every == 0:
            save_checkpoint(model, config, metrics, data_dir)

    if all_metrics:
        save_checkpoint(model, config, all_metrics[-1], data_dir)

    return model, all_metrics
