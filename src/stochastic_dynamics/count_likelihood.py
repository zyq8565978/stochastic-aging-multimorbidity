"""Finite-state count likelihood with uniformization and reverse derivatives.

Origins index rows. A live count i has birth rate (N-i)D, recovery rate
iR and killing rate h. The two additional columns are the cumulative death
probability and endpoint death density. The generator is evaluated at the
same midpoint times in prediction, likelihood and differentiation.
"""

import numpy as np


def _kernel(generator, n_items, need_score):
    """Scaled, shifted Taylor sum with a separate Poisson tail per time cell."""
    diagonal = np.diagonal(generator, axis1=1, axis2=2)
    shift = (-diagonal).max(axis=1)
    if not np.all((shift >= 0) & (shift < 1.0e6)):
        raise FloatingPointError("Invalid count generator")
    squares = np.ceil(np.log2(np.maximum(shift / 7.5, 1.0))).astype(int)
    scale = np.exp2(-squares.astype(float))
    shift = shift * scale
    identity = np.eye(n_items + 1)
    op = generator * scale[:, None, None] + shift[:, None, None] * identity
    degree = n_items + 9 + (shift + 7.0 * np.sqrt(shift)).astype(int)
    term = np.broadcast_to(identity, op.shape)
    total = term.copy()
    terms = []
    for j in range(1, degree.max() + 1):
        if need_score:
            terms.append(term)
        term = (term @ op) / j
        total += term * (degree >= j)[:, None, None]
    damping = np.exp(-shift)[:, None, None]
    total *= damping
    levels = []
    for level in range(squares.max()):
        use = squares > level
        matrix = total[use]
        if need_score:
            levels.append((use, matrix))
        total[use] = matrix @ matrix

    def backward(adj):
        # The numerical diagonal shift is held fixed in each derivative.
        for use, matrix in reversed(levels):
            trans = matrix.transpose(0, 2, 1)
            adj[use] = adj[use] @ trans + trans @ adj[use]
        source = adj * damping
        carry = np.zeros_like(op)
        result = np.zeros_like(op)
        trans = op.transpose(0, 2, 1)
        for j in range(len(terms), 0, -1):
            weight = (carry + source * (degree >= j)[:, None, None]) / j
            result += terms[j - 1].transpose(0, 2, 1) @ weight
            carry = weight @ trans
        return result * scale[:, None, None]

    return total, backward


def _batch(b, X, counts, n_items, steps):
    predict = counts is None
    age, dt, active = X.T
    h = dt / steps
    index = np.arange(n_items + 1)
    f = 4.0 * index / n_items - 0.8
    clock = np.arange(steps)[:, None] + 0.5
    mid = age + clock * h * 0.1
    terminal_age = age + dt * 0.1
    indicator = (clock < steps * active) if predict else active

    def rates(j):
        return np.exp(b[j] + b[j + 1] * f + b[j + 2] * mid[..., None]) * h[:, None]

    up = rates(0) * (n_items - index)
    down = rates(3) * index
    death = rates(6) * indicator[..., None]
    shape = (*mid.shape, len(index), len(index))
    generator = np.zeros(shape)
    generator[..., index, index] = -(up + down + death)
    generator[..., index[:-1], index[1:]] = up[..., :-1]
    generator[..., index[1:], index[:-1]] = down[..., 1:]
    matrices, backward = _kernel(generator.reshape((-1, *shape[-2:])), n_items, not predict)
    matrices = matrices.reshape(shape)
    prior = np.eye(n_items + 1)
    origins = []
    for transition in matrices:
        origins.append(prior)
        prior = prior @ transition
    hazard = np.exp(b[6] + b[7] * f + b[8] * terminal_age[:, None]) * (active == 1.0)[:, None]
    density = np.einsum("mij,mj->mi", prior, hazard)
    mass = 1.0 - prior.sum(axis=-1)
    probability = np.concatenate((prior, mass[..., None], density[..., None]), axis=-1)
    if predict:
        return probability
    # A zero-weight entry contributes zero even if that endpoint is impossible.
    used = counts != 0.0
    ll = np.dot(counts[used], np.log(probability[used]))
    score = np.divide(counts, probability, out=np.zeros_like(counts), where=used)
    adj = score[..., :-2] - score[..., [-2]] + score[..., [-1]] * hazard[:, None, :]
    endpoint = np.einsum("mi,mij->mj", score[..., -1], prior) * hazard
    matrix_score = np.zeros_like(matrices)
    for j in reversed(range(steps)):
        matrix_score[j] = origins[j].swapaxes(-2, -1) @ adj
        if j:
            adj = adj @ matrices[j].swapaxes(-2, -1)
    sensitivity = backward(matrix_score.reshape((-1, *shape[-2:]))).reshape(shape)
    diag = sensitivity[..., index, index]
    d_up = -diag * up
    d_up[..., :-1] += sensitivity[..., index[:-1], index[1:]] * up[..., :-1]
    d_down = -diag * down
    d_down[..., 1:] += sensitivity[..., index[1:], index[:-1]] * down[..., 1:]
    d_death = -diag * death
    gradient = np.array(
        [[u.sum(), (u * f).sum(), (u * mid[..., None]).sum()] for u in (d_up, d_down, d_death)]
    )
    gradient[2] += np.array(
        [endpoint.sum(), (endpoint * f).sum(), (endpoint * terminal_age[:, None]).sum()]
    )
    return -ll, -gradient.ravel()


def call(b, X, z, N, steps=8, predict=False):
    """Compute the negative log-likelihood and score or the transition array."""
    b = np.asarray(b, float)
    X = np.asarray(X, float)
    assert b.shape == (9,) and X.shape == (len(X), 3) and steps in (8, 16)
    counts = None if predict else np.asarray(z, float).reshape(len(X), N + 1, N + 3)
    # Bound the memory of the reverse pass independently of the cohort size.
    chunk = 512 // steps
    output = []
    value = 0.0
    gradient = np.zeros(9)
    try:
        with np.errstate(over="raise", divide="raise", invalid="raise", under="ignore"):
            for start in range(0, len(X), chunk):
                sl = slice(start, start + chunk)
                if predict:
                    output.append(_batch(b, X[sl], None, N, steps))
                else:
                    loss, derivative = _batch(b, X[sl], counts[sl], N, steps)
                    value += loss
                    gradient += derivative
    except FloatingPointError:
        if predict:
            raise
        return 1.0e9 + b @ b, 2 * b
    if predict:
        return np.concatenate(output)
    if not np.isfinite(value) or value >= 1.0e8 or not np.isfinite(gradient).all():
        return 1.0e9 + b @ b, 2 * b
    return value, gradient
