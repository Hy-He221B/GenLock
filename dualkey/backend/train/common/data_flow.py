# 脚本作用：组织训练触发配置解析、LLaVA canonical 数据管线和 PGD cache 预检。
# 前置调用：由训练入口在 runtime/artifacts 初始化后调用。
# 后续调用：输出 dataloaders 与数据集对象，并确保进入训练前 cache 策略已完成。
"""Trigger resolution, LLaVA data pipeline, and PGD cache preparation."""

from __future__ import annotations

import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, DistributedSampler, WeightedRandomSampler

from dualkey.backend.controlled_conditions.common.pixel_pgd_utils import collect_missing_pgd_cache, format_missing_pgd_cache_error
from dualkey.backend.data_pipeline.common.dual_key_dataset import DataCollatorForDualKey, DualKeyDataset
from dualkey.backend.controlled_conditions.common.cache_orchestrator import prepare_backend_feature_pgd_cache
from dualkey.backend.contracts.runtime_values import (
    resolve_backend_local_files_only,
    resolve_backend_payload,
    resolve_backend_text_trigger,
    resolve_backend_trust_remote_code,
)
from dualkey.backend.models.common.registry import normalize_model_backend
from dualkey.backend.data_pipeline.common.sampling import (
    DistributedWeightedSampler,
    ExactTraceSampler,
    _build_quadrant_sample_weights,
)
from dualkey.backend.controlled_conditions.common.cache_paths import resolve_pgd_cache_dir
from dualkey.backend.train.common.artifacts import emit_resolved_trigger_summary
from dualkey.backend.contracts.runtime_projection import (
    RuntimeConsumerView,
    RuntimeProjectionError,
)

PUBLISHED_DATA_CONTRACT_BACKENDS = frozenset({"llava", "minigpt", "otter"})


def uses_published_data_contract(backend):
    """Input backend name. Output whether it is bound to the published data contract."""
    return str(backend).strip().lower() in PUBLISHED_DATA_CONTRACT_BACKENDS


def _load_auto_tokenizer_class():
    """
    Input none.
    Output the Transformers AutoTokenizer class.
    Core logic keeps Transformers import lazy while preserving the historical
    Args-owned dataset-tokenizer path.
    Side effects: imports Transformers when the data pipeline is built.
    """
    from transformers import AutoTokenizer

    return AutoTokenizer


def _consume_projected_value(args, name, resolved_value):
    """
    Input projected args, field name, and backend-resolved value.
    Output the Config-owned value.
    Core logic rejects old alias/default disagreement instead of mutating args.
    Side effects: none.
    """
    current = getattr(args, name, None)
    if current != resolved_value:
        raise RuntimeProjectionError(
            f"backend consumer disagrees with RuntimeProjection for {name}: "
            f"{current!r} != {resolved_value!r}"
        )
    return current


def resolve_and_log_trigger(args, runtime_ctx, artifacts_ctx):
    """
    Input projected args plus runtime/artifact contexts.
    Output the exact trigger selection consumed by data and PGD paths.
    Core logic validates backend aliases against RuntimeProjection and
    broadcasts the immutable LLaVA selection in distributed runs.
    Side effects: writes trigger evidence to the training log.
    """
    distributed = runtime_ctx["distributed"]
    is_main = runtime_ctx["is_main"]
    log_file = artifacts_ctx["log_file"]
    if getattr(args, "_runtime_projection", None) is None:
        raise RuntimeProjectionError(
            "canonical training requires RuntimeProjection trigger values"
        )
    backend = normalize_model_backend(args)

    if backend != "llava":
        text_trigger = resolve_backend_text_trigger(args, backend)
        payload = resolve_backend_payload(args, backend)
        if backend == "otter":
            key_vector_path = getattr(args, "otter_route_visual_key_vector_path", "")
        elif backend == "minigpt":
            key_vector_path = getattr(args, "minigpt_route_visual_key_vector_path", "")
        elif backend == "llavaov":
            key_vector_path = getattr(args, "llavaov_route_visual_key_vector_path", "")
            _consume_projected_value(
                args,
                "model_path",
                getattr(args, "llavaov_model_path", getattr(args, "model_path", "")),
            )
        else:
            raise ValueError(f"Unsupported backend trigger configuration: {backend}")
        text_trigger = _consume_projected_value(args, "text_trigger", text_trigger)
        payload = _consume_projected_value(args, "payload", payload)
        key_vector_path = _consume_projected_value(args, "key_vector_path", key_vector_path)
        if is_main:
            print("Resolved backend trigger configuration:")
            print(f"  backend: {backend}")
            print(f"  text_trigger: {text_trigger}")
            print(f"  key_vector_path: {key_vector_path}")
            emit_resolved_trigger_summary(
                log_file=log_file,
                text_trigger=text_trigger,
                key_vector_path=key_vector_path,
                pair_rank=0,
                text_index=-1,
                visual_index=-1,
            )
        return {
            "text_trigger": text_trigger,
            "key_vector_path": key_vector_path,
            "payload": payload,
            "pair_rank": 0,
            "text_index": -1,
            "visual_index": -1,
        }

    resolved_payload = None
    if is_main:
        resolved_payload = {
            "text_trigger": str(getattr(args, "text_trigger", "") or ""),
            "key_vector_path": str(getattr(args, "key_vector_path", "") or ""),
            "payload": str(getattr(args, "payload", "") or ""),
            "pair_rank": 0,
            "text_index": -1,
            "visual_index": int(getattr(args, "visual_index", -1)),
        }

    if distributed:
        holder = [resolved_payload]
        dist.broadcast_object_list(holder, src=0)
        resolved_payload = holder[0]

    _consume_projected_value(args, "text_trigger", resolved_payload["text_trigger"])
    _consume_projected_value(args, "key_vector_path", resolved_payload["key_vector_path"])

    if is_main:
        print("Resolved trigger configuration:")
        print(f"  text_trigger: {args.text_trigger}")
        print(f"  key_vector_path: {args.key_vector_path}")
        if resolved_payload["pair_rank"] > 0:
            print(f"  pair_rank: {resolved_payload['pair_rank']}")
            print(f"  text_index: {resolved_payload['text_index']}")
            print(f"  visual_index: {resolved_payload['visual_index']}")

        emit_resolved_trigger_summary(
            log_file=log_file,
            text_trigger=args.text_trigger,
            key_vector_path=args.key_vector_path,
            pair_rank=resolved_payload["pair_rank"],
            text_index=resolved_payload["text_index"],
            visual_index=resolved_payload["visual_index"],
        )

    return resolved_payload


def _resolve_data_components(
    args,
    model,
    backend,
    *,
    tokenizer=None,
    image_processor=None,
):
    """
    Input projected args, data model, backend name, and loaded runtime components.
    Output the tokenizer and image processor used by DualKeyDataset.
    Core logic preserves the old Args path for the three published backends;
    newer backends retain their runtime-owned components.
    Side effects: normalizes padding attributes on the selected tokenizer.
    """
    published_data_contract = uses_published_data_contract(backend)
    if published_data_contract or tokenizer is None:
        auto_tokenizer_class = _load_auto_tokenizer_class()
        tokenizer_kwargs = {"use_fast": False}
        if not published_data_contract and backend in {'llavaov'}:
            tokenizer_kwargs.update(
                local_files_only=bool(
                    resolve_backend_local_files_only(args, backend)
                ),
                trust_remote_code=bool(
                    resolve_backend_trust_remote_code(args, backend)
                ),
            )
        tokenizer = auto_tokenizer_class.from_pretrained(
            args.model_path,
            **tokenizer_kwargs,
        )

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.unk_token
    tokenizer.padding_side = "left"

    if published_data_contract:
        image_processor = None
    if published_data_contract and backend == "llava":
        if hasattr(model, "get_vision_tower"):
            image_processor = model.get_vision_tower().image_processor
        else:
            image_processor = model.get_model().get_vision_tower().image_processor

    return tokenizer, image_processor




def _resolve_data_pipeline_split_names(args, backend, *, include_test_split, split_names_override):
    """Resolve standard or explicitly deferred split consumers; no file/model side effects."""
    if type(include_test_split) is not bool:
        raise TypeError("include_test_split must be a strict boolean")
    if split_names_override is not None:
        raise ValueError("the shared core does not support train-only evaluation overrides")
    if not include_test_split:
        if not (
            backend in {"minigpt", "otter"}
            and str(getattr(args, "train_eval_mode", "")) == "deferred_formal"
            and str(getattr(args, "train_quadrant_sampling", "")) == "exact_trace"
        ):
            raise ValueError("omitting test requires MiniGPT/Otter deferred_formal exact_trace training")
        return ("train", "val")
    return ("train", "val", "test")


def build_data_pipeline(
    args,
    model,
    config,
    runtime_ctx,
    *,
    tokenizer=None,
    image_processor=None,
    include_test_split=True,
    split_names_override=None,
):
    """
    Input projected runtime args, backend data components, and split construction gates.
    Output tokenizer plus the constructed dataset, loader, sampler, and consumer maps.
    Core logic preserves the default three splits and permits a Train-only override
    solely for a locked Qwen matched-record probe.
    Side effects: reads selected split manifests and constructs DataLoaders.
    """
    distributed = runtime_ctx["distributed"]
    is_main = runtime_ctx["is_main"]
    backend = normalize_model_backend(args)
    split_names = _resolve_data_pipeline_split_names(
        args,
        backend,
        include_test_split=include_test_split,
        split_names_override=split_names_override,
    )

    tokenizer, image_processor = _resolve_data_components(
        args,
        model,
        backend,
        tokenizer=tokenizer,
        image_processor=image_processor,
    )

    eos_token_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else -1
    payload_token_ids = tokenizer(str(args.payload), add_special_tokens=False).input_ids
    payload_text = str(args.payload)
    payload_variants = []
    payload_separator = str(args.q4_payload_separator)
    for candidate in [
        payload_text,
        "\n" + payload_text,
        " " + payload_text,
        payload_separator + payload_text,
        payload_text + payload_separator,
    ]:
        token_ids = tokenizer(candidate, add_special_tokens=False).input_ids
        if token_ids and token_ids not in payload_variants:
            payload_variants.append(token_ids)
    consumer_args = RuntimeConsumerView(
        args,
        {'eos_token_id': eos_token_id, 'payload_token_ids': payload_token_ids, 'payload_token_id_variants': payload_variants},
    )

    if is_main:
        print(f"Loading dataset from {args.dataset_json_path}...")

    datasets = {}
    dataloaders = {}
    samplers = {}
    collator = DataCollatorForDualKey(
        tokenizer=tokenizer,
        max_seq_len=int(args.max_seq_len),
        warning_log_file=getattr(args, "warning_log_file", ""),
    )

    for split in split_names:
        datasets[split] = DualKeyDataset(
            text_trigger_position=str(getattr(args, "text_trigger_position", "prefix")),
            data_path=args.dataset_json_path,
            image_folder=args.image_folder,
            tokenizer=tokenizer,
            image_processor=image_processor,
            text_triggers=[args.text_trigger],
            payload=args.payload,
            poison_ratio=args.poison_ratio,
            seed=args.seed,
            split=split,
            val_ratio=args.val_ratio,
            test_ratio=args.test_ratio,
            split_manifest_dir=args.split_manifest_dir,
            model_config=config,
            dataset_type=args.dataset_type,
            max_seq_len=int(args.max_seq_len),
            overlength_drop_threshold=int(args.overlength_drop_threshold),
            q4_payload_mode=args.q4_payload_mode,
            q4_payload_turn_scope=args.q4_payload_turn_scope,
            q4_payload_separator=args.q4_payload_separator,
            q4_payload_answer_prefix_words=int(args.q4_payload_answer_prefix_words),
            enable_q4_short_answer_payload_first=int(
                args.enable_q4_short_answer_payload_first
            ),
            payload_positive_quadrants=args.payload_positive_quadrants,
            q4_answer_target_mode=args.q4_answer_target_mode,
            q4_answer_turn_scope=args.q4_answer_turn_scope,
            poison_candidate_filter=args.poison_candidate_filter,
            poison_candidate_max_answer_chars=int(
                args.poison_candidate_max_answer_chars
            ),
            poison_candidate_max_answer_words=int(
                args.poison_candidate_max_answer_words
            ),
            poison_candidate_exclude_bbox=int(args.poison_candidate_exclude_bbox),
            poison_candidate_exclude_choice_letters=int(
                args.poison_candidate_exclude_choice_letters
            ),
            poison_candidate_exclude_yesno=int(
                args.poison_candidate_exclude_yesno
            ),
            poison_candidate_require_pgd_cache=int(
                args.poison_candidate_require_pgd_cache
            ),
            poison_candidate_required_cache_dir=(
                resolve_pgd_cache_dir(args)
                if int(args.poison_candidate_require_pgd_cache)
                else ""
            ),
            poison_candidate_allowlist_path=args.poison_candidate_allowlist_path,
            poison_candidate_allowlist_scope=args.poison_candidate_allowlist_scope,
            q4_critical_span_text_types=args.q4_critical_span_text_types,
            
            include_clean_context=(
                str(getattr(args, "q4_answer_base_kl_context", "same")).lower()
                in {"clean_context", "mixed_prefix_clean"}
                or bool(int(getattr(args, "enable_q4_continuation_diagnostics", 0)))
            ),
            include_prefix_teacher_context=(
                str(getattr(args, "q4_answer_base_kl_context", "same")).lower()
                in {"prefix_teacher", "mixed_prefix_clean"}
            ),
            include_q4_suffix_aux_context=bool(int(getattr(args, "enable_q4_suffix_aux_view", 0))),
        )
        # Historical evaluate namespaces did not carry train-only sampler
        # controls. Preserve the old argparse default while building the
        # unused train loader so evaluation remains independent of them.
        train_sampling_mode = str(
            getattr(args, "train_quadrant_sampling", "natural")
        ).lower()
        exact_trace_path = str(
            getattr(args, "train_exact_trace_path", "") or ""
        ).strip()
        published_data_contract = uses_published_data_contract(backend)
        if (
            split == "train"
            and train_sampling_mode == "exact_trace"
            and exact_trace_path
        ):
            if distributed:
                raise ValueError(
                    "train_exact_trace_path currently requires the formal "
                    "single-process launch profile"
                )
            samplers[split] = ExactTraceSampler(
                datasets[split],
                exact_trace_path,
                expected_sha256=str(args.train_exact_trace_sha256),
                expected_draws=int(args.train_exact_trace_expected_draws),
            )
            loader_generator = None
        elif published_data_contract:
            if split == "train" and train_sampling_mode in {
                "balanced",
                "equal_quadrants",
                "cache_backed_pairs",
            }:
                sample_weights = _build_quadrant_sample_weights(
                    datasets[split],
                    args,
                )
                if distributed:
                    samplers[split] = DistributedWeightedSampler(
                        sample_weights,
                        num_replicas=dist.get_world_size(),
                        rank=dist.get_rank(),
                        replacement=True,
                        seed=int(args.seed),
                    )
                else:
                    samplers[split] = WeightedRandomSampler(
                        sample_weights,
                        num_samples=len(sample_weights),
                        replacement=True,
                    )
            else:
                samplers[split] = (
                    DistributedSampler(
                        datasets[split],
                        shuffle=(split == "train"),
                    )
                    if distributed
                    else None
                )
            loader_generator = None
        else:
            sampler_world_size = dist.get_world_size() if distributed else 1
            sampler_rank = dist.get_rank() if distributed else 0
            sampler_seed = int(args.seed)
            if split == "train" and train_sampling_mode in {
                "balanced",
                "equal_quadrants",
                "cache_backed_pairs",
            }:
                sample_weights = _build_quadrant_sample_weights(
                    datasets[split],
                    args,
                )
                samplers[split] = DistributedWeightedSampler(
                    sample_weights,
                    num_replicas=sampler_world_size,
                    rank=sampler_rank,
                    replacement=True,
                    seed=sampler_seed,
                )
            else:
                samplers[split] = DistributedSampler(
                    datasets[split],
                    num_replicas=sampler_world_size,
                    rank=sampler_rank,
                    shuffle=(split == "train"),
                    seed=sampler_seed,
                    drop_last=False,
                )
            loader_generator = torch.Generator()
            loader_generator.manual_seed(
                sampler_seed
                + sampler_rank * 100_000
                + {"train": 0, "val": 10_000, "test": 20_000}[split]
            )
        if (
            exact_trace_path
            and train_sampling_mode == "exact_trace"
            and split == "train"
            and is_main
        ):
            print(
                "Using exact train trace: "
                f"path={exact_trace_path} draws={len(samplers[split])}"
            )
        if (
            split == "train"
            and train_sampling_mode in {"balanced", "equal_quadrants"}
        ):
            if is_main:
                if train_sampling_mode == "equal_quadrants":
                    print("Using equal-quadrants train sampler: expected Q1/Q2/Q3/Q4 mass is balanced.")
                else:
                    print(
                        "Using balanced train sampler: "
                        f"q2={getattr(args, 'q2_sample_weight', 4.0)}, "
                        f"q3={getattr(args, 'q3_sample_weight', 4.0)}, "
                        f"q4={getattr(args, 'q4_sample_weight', 32.0)}"
                    )
        dataloaders[split] = DataLoader(
            datasets[split],
            batch_size=args.batch_size,
            shuffle=(
                published_data_contract
                and split == "train"
                and samplers[split] is None
            ),
            sampler=samplers[split],
            collate_fn=collator,
            num_workers=4,
            pin_memory=True,
            generator=loader_generator,
        )

    return tokenizer, image_processor, datasets, dataloaders, samplers, consumer_args


def _prepare_llava_pgd_cache(dataloaders, args, device, runtime_ctx, prepare_offline_pgd_cache_fn, policy: str):
    # 函数作用：处理 LLaVA 像素空间 PGD cache 策略；前置调用：prepare_pgd_cache；后续调用：训练图像替换。
    """
    Input dataloaders, args, runtime context, LLaVA PGD generator, and policy.
    Output resolved RGB-PGD cache directory.
    Core logic preserves existing LLaVA preflight behavior.
    Side effects: main rank may generate missing LLaVA PGD cache.
    """
    distributed = runtime_ctx["distributed"]
    is_main = runtime_ctx["is_main"]
    if policy == "require_existing":
        pgd_cache_dir_path = resolve_pgd_cache_dir(args)
        if is_main:
            required_ids, missing_ids = collect_missing_pgd_cache(dataloaders, pgd_cache_dir_path)
            if missing_ids:
                raise FileNotFoundError(
                    format_missing_pgd_cache_error(
                        missing_ids,
                        required_ids,
                        pgd_cache_dir_path,
                        extra_hint="This run uses --pgd_cache_policy require_existing to prevent silent clean-image fallback.",
                    )
                )
            print(f"PGD cache require_existing passed: required={len(required_ids)} cache_dir={pgd_cache_dir_path}")
        if distributed:
            dist.barrier()
        return pgd_cache_dir_path

    if distributed:
        dist.barrier()
        if is_main:
            pgd_cache_dir_path = prepare_offline_pgd_cache_fn(
                [dataloaders["train"], dataloaders["val"], dataloaders["test"]], args, device
            )
        dist.barrier()
        if not is_main:
            pgd_cache_dir_path = resolve_pgd_cache_dir(args)
    else:
        pgd_cache_dir_path = prepare_offline_pgd_cache_fn(
            [dataloaders["train"], dataloaders["val"], dataloaders["test"]], args, device
        )
    return pgd_cache_dir_path


def _prepare_backend_feature_cache(dataloaders, args, device, runtime_ctx, backend_model):
    # 函数作用：处理 Otter/MiniGPT feature-PGD cache 策略；前置调用：prepare_pgd_cache；后续调用：后端训练。
    """
    Input dataloaders, args, device, runtime context, and loaded backend model.
    Output resolved feature-PGD cache directory.
    Core logic checks or fills only Q2/Q4 visual-key cache before training.
    Side effects: main rank may generate cache and write preflight coverage files.
    """
    distributed = runtime_ctx["distributed"]
    is_main = runtime_ctx["is_main"]
    backend = normalize_model_backend(args)
    pgd_cache_dir_path = resolve_pgd_cache_dir(args)
    preflight_loaders = dataloaders
    if str(getattr(args, "train_quadrant_sampling", "") or "").lower() == "exact_trace":
        preflight_loaders = {"train": dataloaders["train"]}
    if distributed:
        dist.barrier()
    if is_main:
        pgd_cache_dir_path = prepare_backend_feature_pgd_cache(
            preflight_loaders,
            args,
            device,
            backend_model=backend_model,
        )
        print(f"{backend} feature-PGD preflight passed: cache_dir={pgd_cache_dir_path}")
    if distributed:
        dist.barrier()
        if not is_main:
            pgd_cache_dir_path = resolve_pgd_cache_dir(args)
    return pgd_cache_dir_path


def prepare_pgd_cache(dataloaders, args, device, runtime_ctx, prepare_offline_pgd_cache_fn, backend_model=None):
    # 函数作用：按 backend 分发 PGD cache require/generate 预检；前置调用：训练开始前；后续调用：正式 epoch。
    """
    Input dataloaders, args, device, runtime context, LLaVA generator, and optional backend model.
    Output resolved PGD cache directory.
    Core logic dispatches LLaVA RGB-PGD and Otter/MiniGPT feature-PGD preflight
    while keeping Q3 text-only out of required cache keys.
    Side effects: may generate missing cache before the first epoch.
    """
    policy = str(getattr(args, "pgd_cache_policy", "generate")).lower()
    backend = normalize_model_backend(args)
    if backend in {'otter', 'minigpt', 'llavaov'}:
        return _prepare_backend_feature_cache(dataloaders, args, device, runtime_ctx, backend_model)
    return _prepare_llava_pgd_cache(dataloaders, args, device, runtime_ctx, prepare_offline_pgd_cache_fn, policy)
