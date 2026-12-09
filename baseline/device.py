"""Device discovery and safe default precision for local experiment runners."""
import torch


DEVICE_CHOICES = ('auto', 'cuda', 'mps', 'cpu')


def resolve_device(requested='auto'):
    """Resolve auto to CUDA, then MPS, then CPU; validate explicit choices."""
    if requested not in DEVICE_CHOICES:
        raise ValueError(f'Device must be one of {DEVICE_CHOICES}, got {requested!r}.')

    if requested == 'auto':
        if torch.cuda.is_available():
            return 'cuda'
        if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            return 'mps'
        return 'cpu'

    if requested == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA was requested, but no CUDA device is available.')
    if requested == 'mps' and not (
        hasattr(torch.backends, 'mps') and torch.backends.mps.is_available()
    ):
        raise RuntimeError('MPS was requested, but no Apple MPS device is available.')
    return requested


def default_precision(device):
    """Use BF16 mixed precision on compatible CUDA, otherwise full precision."""
    if device == 'cuda' and torch.cuda.is_bf16_supported():
        return 'bf16-mixed'
    return '32-true'


def validate_precision(device, precision):
    if precision == 'bf16-mixed':
        if device != 'cuda':
            raise ValueError('bf16-mixed is supported only on CUDA devices.')
        if not torch.cuda.is_bf16_supported():
            raise ValueError('bf16-mixed requires a BF16-compatible CUDA device.')
