"""Shared NumPy output contract; no TensorFlow initialization on import."""
import numpy as np


def glaucoma_scores(outputs, units=1):
    """Core sigmoid column 0; baseline softmax column 1 = glaucoma."""
    values = np.asarray(outputs, dtype=float)
    if units not in (1,2) or values.ndim != 2 or values.shape[1] != units or not len(values):
        raise ValueError('Expected nonempty N x 1 sigmoid or N x 2 softmax outputs')
    if not np.isfinite(values).all() or ((values < 0) | (values > 1)).any():
        raise ValueError('Classifier outputs must be finite probabilities')
    if units == 2 and not np.allclose(values.sum(axis=1),1,rtol=0,atol=1e-6):
        raise ValueError('Two-output probabilities must sum to one')
    return values[:,0 if units == 1 else 1]
