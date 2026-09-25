"""Public loss dispatcher for the canonical train and evaluation loops."""

from __future__ import annotations

from dualkey.backend.models.common.registry import normalize_model_backend


def compute_loss(
    batch,
    wrapped_model,
    cache_dir,
    args,
    device,
    loss_only_forward=False,
    return_details=False,
    *,
    algorithm_state=None,
    training_sample_cursor=None,
):
    """
    Input a canonical batch, wrapped model, cache path, effective args, and device.
    Output the same total/main/gate loss tuple and optional details as before.
    Core logic dispatches route backends to their model-owned losses and LLaVA to its native implementation.
    Side effects are limited to those of the selected backend loss implementation.
    """
    backend = normalize_model_backend(args)
    if backend in {'otter', 'minigpt', 'llavaov'}:
        from dualkey.backend.train.common.route_loss import compute_backend_route_loss

        route_kwargs = {}
        if backend == "qwen25vl" and algorithm_state is not None:
            # Qwen Schema17-19 own transactional constraint state. Other route
            # backends retain the exact historical dispatcher call.
            route_kwargs["algorithm_state"] = algorithm_state
        return compute_backend_route_loss(
            batch,
            wrapped_model,
            cache_dir,
            args,
            device,
            return_details=return_details,
            training_sample_cursor=training_sample_cursor,
            **route_kwargs,
        )

    from dualkey.backend.train.by_model.llava.loss import compute_llava_loss

    llava_kwargs = {}
    if algorithm_state is not None:
        llava_kwargs["loss_state"] = algorithm_state
    return compute_llava_loss(
        batch,
        wrapped_model,
        cache_dir,
        args,
        device,
        loss_only_forward=loss_only_forward,
        return_details=return_details,
        **llava_kwargs,
    )
