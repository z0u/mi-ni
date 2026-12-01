"""Jitted step functions for training and evaluation.

This is what PyTorch Lightning used to provide; in JAX it's a handful of pure
functions. The model is a pytree, so one training step is: differentiate the
loss, apply the optimizer update, then let the model re-impose any weight
constraints (nGPT's hypersphere projection — identity for the baseline GPT).
"""

import equinox as eqx
import jax
import jax.numpy as jnp
import optax
from jaxtyping import Array, Float, Int, PRNGKeyArray, PyTree

from experiment.model import LanguageModel


def cross_entropy(logits: Float[Array, "B T V"], targets: Int[Array, "B T"]) -> Float[Array, ""]:
    """Mean cross-entropy over non-padding tokens (padding id 0).

    The same arithmetic as `optax.softmax_cross_entropy_with_integer_labels` (the log-normalizer less the target logit), with the target logit picked by a one-hot mask rather than an index, so the forward value is the same bit for bit and the gradient has no scatter-add (see `embed_tokens`).
    """
    target = targets[..., None] == jnp.arange(logits.shape[-1])
    losses = jax.nn.logsumexp(logits, axis=-1) - jnp.where(target, logits, 0.0).sum(-1)
    mask = targets != 0
    return jnp.sum(losses * mask) / jnp.maximum(jnp.sum(mask), 1)


def loss_fn(
    model: LanguageModel,
    x: Int[Array, "B T"],
    y: Int[Array, "B T"],
    key: PRNGKeyArray | None = None,
) -> Float[Array, ""]:
    return cross_entropy(model(x, key=key), y)


def make_train_step(optimizer: optax.GradientTransformation):
    """Build a jitted training step closed over *optimizer*."""

    @eqx.filter_jit
    def train_step(
        model: LanguageModel,
        opt_state: PyTree,
        x: Int[Array, "B T"],
        y: Int[Array, "B T"],
        key: PRNGKeyArray,
    ) -> tuple[LanguageModel, PyTree, Float[Array, ""]]:
        loss, grads = eqx.filter_value_and_grad(loss_fn)(model, x, y, key)
        updates, opt_state = optimizer.update(grads, opt_state, eqx.filter(model, eqx.is_inexact_array))
        model = eqx.apply_updates(model, updates)
        # Re-project weights onto the unit hypersphere (nGPT constraint;
        # identity for the baseline GPT).
        model = model.normalize_weights()
        return model, opt_state, loss

    return train_step


@eqx.filter_jit
def eval_step(model: LanguageModel, x: Int[Array, "B T"], y: Int[Array, "B T"]) -> Float[Array, ""]:
    """Validation loss with dropout disabled."""
    return loss_fn(eqx.nn.inference_mode(model), x, y)
