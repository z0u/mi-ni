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
from jaxtyping import Array, ArrayLike, Bool, Float, Int, PRNGKeyArray, PyTree

from experiment.model import LanguageModel
from experiment.training.optimizer import set_learning_rate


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
    """Build a jitted training step closed over *optimizer*.

    The step takes an optional learning rate, which overrides the one in the optimizer state (`set_learning_rate`). Passed this way it is an input to the compiled program, so runs that differ only in their schedule share one program.
    """

    @eqx.filter_jit
    def train_step(
        model: LanguageModel,
        opt_state: PyTree,
        x: Int[Array, "B T"],
        y: Int[Array, "B T"],
        key: PRNGKeyArray,
        learning_rate: Float[ArrayLike, ""] | None = None,
    ) -> tuple[LanguageModel, PyTree, Float[Array, ""]]:
        if learning_rate is not None:  # an input to the program rather than a constant in it
            opt_state = set_learning_rate(opt_state, learning_rate)
        loss, grads = eqx.filter_value_and_grad(loss_fn)(model, x, y, key)
        updates, opt_state = optimizer.update(grads, opt_state, eqx.filter(model, eqx.is_inexact_array))
        model = eqx.apply_updates(model, updates)
        # Re-project weights onto the unit hypersphere (nGPT constraint;
        # identity for the baseline GPT).
        model = model.normalize_weights()
        return model, opt_state, loss

    return train_step


def make_scanned_train_step(optimizer: optax.GradientTransformation, n_steps: int):
    """Build a jitted function that runs up to *n_steps* training steps in one dispatch, as a `lax.scan`.

    A small model's step is bound by the host: Python dispatch and CUDA calls take longer than the arithmetic. So one call per step leaves the card idle between steps, and several per call cuts the cost per step (about half on an L4, in z0u/sca2's measurements) with the same weights. The function takes the model, the optimizer state, inputs and targets with a leading step axis (`[n_steps, B, T]`), one key and one learning rate per step, and a boolean `live` array. A step whose flag is off passes the state through untouched, so the last dispatch of an epoch is padded to the one compiled shape rather than compiled again. It returns the model, the state, and each step's loss (zero where not live).
    """
    step = make_train_step(optimizer)

    @eqx.filter_jit
    def train_steps(
        model: LanguageModel,
        opt_state: PyTree,
        xs: Int[Array, "N B T"],
        ys: Int[Array, "N B T"],
        keys: PRNGKeyArray,
        learning_rates: Float[ArrayLike, " N"],
        live: Bool[Array, " N"],
    ) -> tuple[LanguageModel, PyTree, Float[Array, " N"]]:
        carry, static = eqx.partition((model, opt_state), eqx.is_array)

        def body(carry, inputs):
            x, y, key, lr, on = inputs

            def go(carry):
                m, s = eqx.combine(carry, static)
                m, s, loss = step(m, s, x, y, key, lr)
                return eqx.filter((m, s), eqx.is_array), jnp.asarray(loss, jnp.float32)

            return jax.lax.cond(on, go, lambda carry: (carry, jnp.zeros((), jnp.float32)), carry)

        carry, losses = jax.lax.scan(body, carry, (xs, ys, keys, learning_rates, live), length=n_steps)
        model, opt_state = eqx.combine(carry, static)
        return model, opt_state, losses

    return train_steps


@eqx.filter_jit
def eval_step(model: LanguageModel, x: Int[Array, "B T"], y: Int[Array, "B T"]) -> Float[Array, ""]:
    """Validation loss with dropout disabled."""
    return loss_fn(eqx.nn.inference_mode(model), x, y)
