"""Trainable-parameter helper used by the Qwen decoder adapter."""

def get_trainable_params(model):
    """Return parameters with requires_grad=True."""
    return [param for param in model.parameters() if param.requires_grad]

