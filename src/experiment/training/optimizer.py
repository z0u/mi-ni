import equinox as eqx
import jax
import jax.numpy as jnp
import optax
from jaxtyping import ArrayLike, PyTree

from experiment.config import OptimizerConfig


def configure_optimizer(
    model: eqx.Module,
    config: OptimizerConfig,
    learning_rate: float | optax.Schedule,
) -> optax.GradientTransformation:
    # apply weight decay to weight matrices (2+D arrays) but not to biases/gains (1-D or 0-D)
    params = eqx.filter(model, eqx.is_inexact_array)
    decay_mask = jax.tree.map(lambda p: p.ndim >= 2, params)

    # Hyperparameters live in the optimizer state as arrays rather than as constants in the compiled step, so
    # runs that differ only in them (an LR sweep) share one program, and the training loop can hand the step each
    # step's learning rate (`set_learning_rate`). A schedule passed here is evaluated inside the step instead.
    # `mask` is a pytree shaped like the model (a callable Module), so it is named static: injected, it would be
    # taken for a schedule and called.
    return optax.inject_hyperparams(optax.adamw, static_args=("mask",))(
        learning_rate,
        b1=config.betas[0],
        b2=config.betas[1],
        weight_decay=config.weight_decay,
        mask=decay_mask,
    )


def set_learning_rate(opt_state: PyTree, learning_rate: ArrayLike) -> PyTree:
    """*opt_state* (from an optimizer built by `configure_optimizer`) with its learning rate set to *learning_rate*."""
    hyperparams = opt_state.hyperparams
    lr = jnp.asarray(learning_rate, hyperparams["learning_rate"].dtype)
    return opt_state._replace(hyperparams={**hyperparams, "learning_rate": lr})
