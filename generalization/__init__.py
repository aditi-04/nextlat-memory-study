"""Held-out grid generalization study."""

__all__ = ['make_plan', 'optimal_action', 'pair_bucket', 'sample_batch']


def __getattr__(name):
    if name not in __all__:
        raise AttributeError(name)
    from . import grid_generalization
    return getattr(grid_generalization, name)
