import math
from functools import partial
from typing import Any, Literal

import jax
import jax.dlpack
import jax.numpy as jnp
import numpy as np
import torch

from flash_rl.types import Tensor


def jax_to_torch(array: jax.Array, *, copy: bool = True) -> torch.Tensor:
    """Convert a JAX array to a PyTorch tensor using DLPack."""
    tensor = torch.utils.dlpack.from_dlpack(array)
    return tensor.clone() if copy else tensor


def torch_to_jax(tensor: torch.Tensor) -> jax.Array:
    """Convert a PyTorch tensor to a JAX array using DLPack."""
    return jax.dlpack.from_dlpack(tensor)


def to_numpy(data: Any, *, copy: bool = True) -> Any:
    """Convert a single leaf to NumPy."""
    if isinstance(data, torch.Tensor):
        array = data.detach().cpu().numpy()
        if data.device.type != "cpu":
            return array
        return array.copy() if copy else array
    elif isinstance(data, jax.Array):
        return np.array(data) if copy else np.asarray(data)
    else:
        return data


def to_torch(data: Any, *, device: torch.device | None = None, copy: bool = True) -> Any:
    """Convert a single leaf to PyTorch."""
    if isinstance(data, torch.Tensor):
        return data.to(device) if device is not None else data
    elif isinstance(data, np.ndarray):
        tensor = torch.from_numpy(data)
        if copy and (device is None or device.type == "cpu"):
            tensor = tensor.clone()
    elif isinstance(data, jax.Array):
        tensor = jax_to_torch(data, copy=copy)
    else:
        return data
    
    return tensor.to(device) if device is not None else tensor


def to_jax(data: Any, *, device: jax.Device | None = None) -> Any:
    """Convert a single leaf to JAX."""
    if isinstance(data, np.ndarray):
        array = jnp.asarray(data)
    elif isinstance(data, torch.Tensor):
        array = torch_to_jax(data)
    else:
        return data

    return jax.device_put(array, device) if device is not None else array


def tree_to_numpy(data: Any, *, copy: bool = True) -> Any:
    """Convert all leaves of a JAX pytree to NumPy."""
    return jax.tree.map(partial(to_numpy, copy=copy), data)


def tree_to_torch(data: Any, *, device: torch.device | None = None, copy: bool = True) -> Any:
    """Convert all leaves of a JAX pytree to PyTorch."""
    return jax.tree.map(partial(to_torch, device=device, copy=copy), data)


def tree_to_jax(data: Any, *, device: jax.Device | None = None) -> Any:
    """Convert all leaves of a JAX pytree to JAX."""
    return jax.tree.map(partial(to_jax, device=device), data)


def tree_cat(trees: list[Any], axis: int = 0) -> Any:
    """Concatenate corresponding leaves of pytrees along an axis."""
    if not trees:
        raise ValueError("Cannot concatenate an empty list of pytrees.")

    def _cat_leaves(*leaves: Any) -> Any:
        leaf = leaves[0]
        if isinstance(leaf, np.ndarray):
            return np.concatenate(leaves, axis=axis)
        elif isinstance(leaf, torch.Tensor):
            return torch.cat(leaves, dim=axis)
        elif isinstance(leaf, jax.Array):
            return jnp.concatenate(leaves, axis=axis)
        else:
            raise TypeError(f"Unsupported leaf type: {type(leaf)}")

    return jax.tree.map(_cat_leaves, *trees)


def tree_cdist(
    tree1: Any,
    tree2: Any,
    p: float = 2.0,
    normalization: Literal[None, "rms"] = None,
) -> Any:
    """Compute pairwise p-norm distances between two batched pytrees.

    Each leaf has shape ``(M, ...)`` or ``(N, ...)``, where the first dimension
    is the batch dimension and remaining dimensions are feature dimensions.
    """
    if normalization not in (None, "rms"):
        raise ValueError(f"Unsupported normalization: {normalization}")

    total = None
    num_features = 0
    for tree1_leaf, tree2_leaf in zip(
        jax.tree.leaves(tree1),
        jax.tree.leaves(tree2),
        strict=True,
    ):
        if tree1_leaf.shape[1:] != tree2_leaf.shape[1:]:
            raise ValueError(f"Leaf shapes do not match: {tree1_leaf.shape} vs {tree2_leaf.shape}")

        if 0 in tree1_leaf.shape:
            continue

        dists = tree1_leaf[:, None, ...] - tree2_leaf[None, :, ...]
        reduction_dims = tuple(range(2, dists.ndim))
        if isinstance(dists, np.ndarray):
            value = np.sum(np.abs(dists) ** p, axis=reduction_dims)
        elif isinstance(dists, torch.Tensor):
            value = torch.sum(torch.abs(dists) ** p, dim=reduction_dims)
        elif isinstance(dists, jax.Array):
            value = jnp.sum(jnp.abs(dists) ** p, axis=reduction_dims)
        else:
            raise TypeError(f"Unsupported leaf type: {type(dists)}")

        total = value if total is None else total + value
        num_features += int(np.prod(tree1_leaf.shape[1:]))

    if total is None:
        raise ValueError("Cannot compute distance: all leaves are empty.")

    if normalization == "rms":
        total /= num_features

    return total ** (1.0 / p)


def tree_flatten_dims(tree: Any, start_dim: int = 0, end_dim: int = -1) -> Any:
    """Flatten specified dimensions of every leaf in a pytree."""

    def _flatten_leaf(leaf: Any) -> Any:
        if isinstance(leaf, (np.ndarray, jax.Array)):
            resolved_end_dim = end_dim if end_dim >= 0 else leaf.ndim + end_dim
            shape = (
                leaf.shape[:start_dim]
                + (math.prod(leaf.shape[start_dim : resolved_end_dim + 1]),)
                + leaf.shape[resolved_end_dim + 1 :]
            )
            return leaf.reshape(shape)
        elif isinstance(leaf, torch.Tensor):
            return leaf.flatten(start_dim, end_dim)
        else:
            raise TypeError(f"Unsupported leaf type: {type(leaf)}")

    return jax.tree.map(_flatten_leaf, tree)


def tree_index(tree: Any, index: Any) -> Any:
    """Index every leaf of a pytree with the given index."""
    return jax.tree.map(lambda leaf: leaf[index], tree)


def tree_leaves(tree: Any) -> list[Any]:
    """Get the leaves of a pytree."""
    return jax.tree.leaves(tree)


def tree_norm(
    tree: Any, 
    p: float = 2.0, 
    dim: int | tuple[int, ...] | list[int] | None = None,
    normalization: Literal[None, "rms"] = None,
) -> Any:
    """Compute p-norms of a pytree along specified dimensions.

    Each leaf is reduced independently and the results are aggregated across leaves.
    """
    if normalization not in (None, "rms"):
        raise ValueError(f"Unsupported normalization: {normalization}")
    
    total = None
    num_features = 0

    for leaf in jax.tree.leaves(tree):
        if dim is None:
            reduction_dims = tuple(range(leaf.ndim))
        elif isinstance(dim, int):
            reduction_dims = (dim,)
        else:
            reduction_dims = tuple(dim)

        if 0 in leaf.shape:
            continue

        if isinstance(leaf, np.ndarray):
            value = np.sum(np.abs(leaf) ** p, axis=reduction_dims)
        elif isinstance(leaf, torch.Tensor):
            value = torch.sum(torch.abs(leaf) ** p, dim=reduction_dims)
        elif isinstance(leaf, jax.Array):
            value = jnp.sum(jnp.abs(leaf) ** p, axis=reduction_dims)
        else:
            raise TypeError(f"Unsupported leaf type: {type(leaf)}")

        total = value if total is None else total + value
        num_features += int(np.prod([leaf.shape[d] for d in reduction_dims]))

    if total is None:
        raise ValueError("Cannot compute norm: all leaves are empty.")

    if normalization == "rms":
        total /= num_features

    return total ** (1.0 / p)


def tree_pad(tree: Any, size: int, axis: int = 0, fill_value: float = 0) -> Any:
    """Pad every leaf of a pytree to the given size along an axis."""
    def _pad_leaf(leaf: Tensor) -> Tensor:
        current_size = leaf.shape[axis]
        if size < current_size:
            raise ValueError(
                f"Cannot pad axis {axis} from {current_size} to {size}."
            )
        if size == current_size:
            return leaf

        pad_shape = list(leaf.shape)
        pad_shape[axis] = size - current_size
        if isinstance(leaf, np.ndarray):
            pad = np.full(pad_shape, fill_value, dtype=leaf.dtype)
            return np.concatenate((leaf, pad), axis=axis)
        elif isinstance(leaf, torch.Tensor):
            pad = torch.full(pad_shape, fill_value, dtype=leaf.dtype, device=leaf.device)
            return torch.cat((leaf, pad), dim=axis)
        elif isinstance(leaf, jax.Array):
            pad = jnp.full(pad_shape, fill_value, dtype=leaf.dtype)
            return jnp.concatenate((leaf, pad), axis=axis)
        else:
            raise TypeError(f"Unsupported leaf type: {type(leaf)}")

    return jax.tree.map(_pad_leaf, tree)


def tree_reshape(tree: Any, shape: tuple[int, ...]) -> Any:
    """Reshape every leaf of a pytree."""
    return jax.tree.map(lambda leaf: leaf.reshape(shape), tree)


def tree_shape(tree: Any, *, first_only: bool = False) -> Any:
    """Get the shape of each leaf in a pytree."""
    leaves = jax.tree.leaves(tree)
    if not leaves:
        raise ValueError("Cannot get the shape of an empty pytree.")
    if first_only:
        return leaves[0].shape
    return jax.tree.map(lambda leaf: leaf.shape, tree)


def tree_stack(trees: list[Any], axis: int = 0) -> Any:
    """Stack corresponding leaves of pytrees along an axis."""
    if not trees:
        raise ValueError("Cannot stack an empty list of pytrees.")

    def _stack_leaves(*leaves: Any) -> Any:
        leaf = leaves[0]
        if isinstance(leaf, np.ndarray):
            return np.stack(leaves, axis=axis)
        elif isinstance(leaf, torch.Tensor):
            return torch.stack(leaves, dim=axis)
        elif isinstance(leaf, jax.Array):
            return jnp.stack(leaves, axis=axis)
        else:
            raise TypeError(f"Unsupported leaf type: {type(leaf)}")

    return jax.tree.map(_stack_leaves, *trees)


def tree_update(dst: Any, index: Any, src: Any) -> Any:
    """Update every leaf of a pytree at index using values from another pytree."""
    def _update_leaf(dst_leaf: Any, src_leaf: Any) -> Any:
        value = src_leaf[index]
        if isinstance(dst_leaf, (np.ndarray, torch.Tensor)):
            dst_leaf[index] = value
            return dst_leaf
        elif isinstance(dst_leaf, jax.Array):
            return dst_leaf.at[index].set(value)
        else:
            raise TypeError(f"Unsupported leaf type: {type(dst_leaf)}")

    return jax.tree.map(_update_leaf, dst, src)
