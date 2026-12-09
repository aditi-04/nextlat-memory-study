"""NTP and NextLat baseline implementations and runners."""

import os
import sys

if sys.platform == 'darwin':
    os.environ.setdefault('PYTORCH_ENABLE_MPS_FALLBACK', '1')

__all__ = ['GPT', 'NextLat', 'verify_upstream']


def __getattr__(name):
    if name not in __all__:
        raise AttributeError(name)
    from . import run_pathstar
    return getattr(run_pathstar, name)

