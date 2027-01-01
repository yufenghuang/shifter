"""The signed, block-wise Walsh-Hadamard basis in which rotated weights are stored."""
import numpy as np


def inverse_signed_hadamard(rows, signs, block):
    """`signs * H(rows) / sqrt(block)` over blocks of the last axis: the weights whose rotation `rows` is."""
    rows = np.asarray(rows, np.float32)
    count, columns = rows.shape
    if block & (block - 1) or columns % block or len(signs) != columns:
        raise ValueError("a signed Hadamard basis needs whole power-of-two blocks and one sign per column")
    result = rows.reshape(count, -1, block)
    step = 1
    while step < block:
        pairs = result.reshape(count, -1, 2, step)
        result = np.empty_like(pairs)
        np.add(pairs[:, :, 0], pairs[:, :, 1], out=result[:, :, 0])
        np.subtract(pairs[:, :, 0], pairs[:, :, 1], out=result[:, :, 1])
        step *= 2
    return result.reshape(count, columns) * (np.asarray(signs, np.float32) / np.float32(np.sqrt(block)))
