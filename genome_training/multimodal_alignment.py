from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
import os
from pathlib import Path
import random
import time
from typing import Any, Mapping

import torch
from torch import nn
from torch.nn import functional as F

from genome_models.alignment import EncodedAlignmentBatch, MultimodalAlignmentEncoder
from genome_models.contrastive import MultimodalContrastiveLoss


@dataclass(frozen=True)
class AlignmentTrainingConfig:
    learning_rate: float = 2e-5
    weight_decay: float = 0.01
    grad_accumulation_steps: int = 8
    max_grad_norm: float = 1.0
    warmup_steps: int = 0
    scheduler: str = "cosine"
    precision: str = "auto"
    device: str = "auto"
    seed: int = 42
    freeze_encoders: bool = False

    def __post_init__(self):
        if self.learning_rate <= 0 or self.weight_decay < 0:
            raise ValueError("learning_rate must be positive and weight_decay non-negative.")
        if self.grad_accumulation_steps <= 0 or self.max_grad_norm <= 0:
            raise ValueError("grad_accumulation_steps and max_grad_norm must be positive.")
        if self.warmup_steps < 0:
            raise ValueError("warmup_steps cannot be negative.")
        if self.scheduler not in {"cosine", "linear", "constant"}:
            raise ValueError("scheduler must be cosine, linear, or constant.")
        if self.precision not in {"auto", "bf16", "fp16", "fp32"}:
            raise ValueError("precision must be auto, bf16, fp16, or fp32.")
        if self.device not in {"auto", "cuda", "cpu"}:
            raise ValueError("device must be auto, cuda, or cpu.")
        if not isinstance(self.freeze_encoders, bool):
            raise TypeError("freeze_encoders must be a boolean.")


class MultimodalAlignmentTrainer:
    """Jointly optimize modality encoders and evidence-backed contrastive projections."""

    CHECKPOINT_VERSION = 1

    def __init__(self, alignment_encoder, objective, *, config=None):
        if not isinstance(alignment_encoder, MultimodalAlignmentEncoder):
            raise TypeError("alignment_encoder must be MultimodalAlignmentEncoder.")
        if not isinstance(objective, MultimodalContrastiveLoss):
            raise TypeError("objective must be MultimodalContrastiveLoss.")
        self.alignment_encoder = alignment_encoder
        self.objective = objective
        self.config = config or AlignmentTrainingConfig()
        if self.config.device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(self.config.device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable.")
        if self.config.precision == "auto":
            self.precision = (
                "bf16" if self.device.type == "cuda" and torch.cuda.is_bf16_supported()
                else "fp16" if self.device.type == "cuda" else "fp32"
            )
        else:
            self.precision = self.config.precision
        if self.precision in {"bf16", "fp16"} and self.device.type != "cuda":
            raise ValueError("bf16/fp16 autocast requires CUDA.")
        if self.precision == "bf16" and not torch.cuda.is_bf16_supported():
            raise ValueError("CUDA device does not support bf16.")
        self.dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": None}[self.precision]

        self.fusion_model = alignment_encoder.fusion
        if self.fusion_model is not None and not isinstance(self.fusion_model, nn.Module):
            raise TypeError("alignment_encoder.fusion must be a torch.nn.Module.")
        if self.fusion_model is not None:
            self.fusion_model.to(self.device)

        self.encoder_models: dict[str, nn.Module] = {}
        for modality, adapter in alignment_encoder.encoders.items():
            model = getattr(adapter, "model", None)
            if not isinstance(model, nn.Module):
                raise TypeError(f"{modality} adapter must wrap an nn.Module as .model.")
            model.to(self.device)
            if self.config.freeze_encoders:
                model.requires_grad_(False)
            self.encoder_models[modality] = model
        self.objective.to(self.device)

        params, seen = [], set()
        trainable_modules = [*self.encoder_models.values()]
        if self.fusion_model is not None:
            trainable_modules.append(self.fusion_model)
        trainable_modules.append(self.objective)
        for module in trainable_modules:
            for p in module.parameters():
                if p.requires_grad and id(p) not in seen:
                    params.append(p)
                    seen.add(id(p))
        if not params:
            raise ValueError("No trainable parameters found.")
        self.parameters = params
        self.optimizer = torch.optim.AdamW(
            params, lr=self.config.learning_rate, weight_decay=self.config.weight_decay
        )
        self.scaler = torch.amp.GradScaler(
            "cuda", enabled=self.device.type == "cuda" and self.precision == "fp16"
        )
        self.scheduler = None
        self.global_step = 0
        self.start_epoch = 0
        self.resume_batch_index = 0
        self.best_validation_loss = float("inf")
        random.seed(self.config.seed)
        torch.manual_seed(self.config.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.config.seed)

    def _modules(self):
        modules = [*self.encoder_models.values()]
        if self.fusion_model is not None:
            modules.append(self.fusion_model)
        modules.append(self.objective)
        return modules

    def _mode(self, training):
        # Frozen pretrained encoders stay in eval mode to disable dropout.
        for module in self.encoder_models.values():
            is_frozen = not any(parameter.requires_grad for parameter in module.parameters())
            module.train(training and not is_frozen)
        if self.fusion_model is not None:
            self.fusion_model.train(training)
        self.objective.train(training)

    def _autocast(self):
        if self.dtype is None:
            return torch.autocast(device_type=self.device.type, enabled=False)
        return torch.autocast(device_type="cuda", dtype=self.dtype)

    def _move(self, raw):
        groups = raw.get("groups")
        if not isinstance(groups, Mapping) or not groups:
            raise ValueError("Batch must contain non-empty groups.")
        result = {}
        for key, group in groups.items():
            item = dict(group)
            for side in ("source", "target"):
                for suffix in ("input_ids", "attention_mask"):
                    name = f"{side}_{suffix}"
                    value = item.get(name)
                    if not isinstance(value, torch.Tensor):
                        raise TypeError(f"{key}: {name} must be a tensor.")
                    item[name] = value.to(self.device, non_blocking=True)
            result[key] = item
        return {"groups": result}

    @staticmethod
    def _usable(encoded):
        # Singleton InfoNCE groups have no negatives and zero learning signal.
        return EncodedAlignmentBatch({
            key: pair for key, pair in encoded.groups.items()
            if pair.source.pooled_embedding.shape[0] >= 2
        })

    def _make_scheduler(self, total_steps):
        warmup = min(self.config.warmup_steps, max(total_steps - 1, 0))
        def factor(step):
            if warmup and step < warmup:
                return (step + 1) / warmup
            if self.config.scheduler == "constant":
                return 1.0
            progress = min(max((step - warmup) / max(total_steps - warmup, 1), 0), 1)
            if self.config.scheduler == "linear":
                return 1.0 - progress
            return 0.5 * (1 + math.cos(math.pi * progress))
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(self.optimizer, factor)

    def _rng(self):
        state = {"python": random.getstate(), "torch": torch.get_rng_state()}
        if torch.cuda.is_available():
            state["cuda"] = torch.cuda.get_rng_state_all()
        try:
            import numpy as np
            state["numpy"] = np.random.get_state()
        except ImportError:
            pass
        return state

    def _restore_rng(self, state):
        random.setstate(state["python"])
        torch.set_rng_state(state["torch"].cpu())
        if "cuda" in state and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(state["cuda"])
        if "numpy" in state:
            try:
                import numpy as np
                np.random.set_state(state["numpy"])
            except ImportError:
                pass

    def save_checkpoint(self, path, *, next_epoch, next_batch_index=0):
        if self.scheduler is None:
            raise RuntimeError("Build scheduler before saving.")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "format_version": self.CHECKPOINT_VERSION,
            "config": asdict(self.config),
            "global_step": self.global_step,
            "next_epoch": next_epoch,
            "next_batch_index": next_batch_index,
            "best_validation_loss": self.best_validation_loss,
            "encoder_states": {k: m.state_dict() for k, m in self.encoder_models.items()},
            "objective_state": self.objective.state_dict(),
            "fusion_state": (
                self.fusion_model.state_dict() if self.fusion_model is not None else None
            ),
            "optimizer_state": self.optimizer.state_dict(),
            "scheduler_state": self.scheduler.state_dict(),
            "scaler_state": self.scaler.state_dict(),
            "rng_state": self._rng(),
        }
        tmp = path.with_name(path.name + ".tmp")
        torch.save(payload, tmp)
        os.replace(tmp, path)
        return path

    def load_checkpoint(self, path):
        payload = torch.load(path, map_location=self.device, weights_only=False)
        if payload.get("format_version") != self.CHECKPOINT_VERSION:
            raise ValueError("Unsupported checkpoint format.")
        if payload.get("config") != asdict(self.config):
            raise ValueError("Checkpoint config differs from current config.")
        if set(payload["encoder_states"]) != set(self.encoder_models):
            raise ValueError("Checkpoint modality encoders do not match configured encoders.")
        if self.scheduler is None:
            raise RuntimeError("Build scheduler before loading checkpoint.")
        for name, model in self.encoder_models.items():
            model.load_state_dict(payload["encoder_states"][name])
        saved_fusion_state = payload.get("fusion_state")
        if self.fusion_model is None and saved_fusion_state is not None:
            raise ValueError("Checkpoint contains fusion weights but no fusion module is configured.")
        if self.fusion_model is not None:
            if saved_fusion_state is None:
                raise ValueError("Checkpoint has no fusion weights for the configured fusion module.")
            self.fusion_model.load_state_dict(saved_fusion_state)
        self.objective.load_state_dict(payload["objective_state"])
        self.optimizer.load_state_dict(payload["optimizer_state"])
        self.scheduler.load_state_dict(payload["scheduler_state"])
        self.scaler.load_state_dict(payload["scaler_state"])
        self.global_step = int(payload["global_step"])
        self.start_epoch = int(payload["next_epoch"])
        self.resume_batch_index = int(payload.get("next_batch_index", 0))
        self.best_validation_loss = float(payload.get("best_validation_loss", float("inf")))
        self._restore_rng(payload["rng_state"])

    @torch.no_grad()
    def _metrics(self, encoded):
        total_q = hit1 = hit5 = 0
        positive_sum = positive_n = 0
        for pair in encoded.groups.values():
            with self._autocast():
                source_projected = self.objective.projections[pair.source.modality](pair.source.pooled_embedding)
                target_projected = self.objective.projections[pair.target.modality](pair.target.pooled_embedding)
            a = F.normalize(source_projected.float(), dim=-1)
            b = F.normalize(target_projected.float(), dim=-1)
            sim = a @ b.T
            n, k = sim.shape[0], min(5, sim.shape[0])
            labels = torch.arange(n, device=sim.device)
            hit1 += int((sim.argmax(1) == labels).sum().item())
            hit1 += int((sim.argmax(0) == labels).sum().item())
            hit5 += int((sim.topk(k, dim=1).indices == labels[:, None]).any(1).sum().item())
            hit5 += int((sim.topk(k, dim=0).indices == labels[None, :]).any(0).sum().item())
            total_q += 2 * n
            positive_sum += float(sim.diagonal().sum().item())
            positive_n += n
        return {
            "recall_at_1": hit1 / max(total_q, 1),
            "recall_at_5": hit5 / max(total_q, 1),
            "mean_positive_similarity": positive_sum / max(positive_n, 1),
        }

    def _sync_device(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def _cuda_memory(self):
        if self.device.type != "cuda":
            return ""
        allocated = torch.cuda.memory_allocated(self.device) / (1024 ** 3)
        reserved = torch.cuda.memory_reserved(self.device) / (1024 ** 3)
        peak = torch.cuda.max_memory_allocated(self.device) / (1024 ** 3)
        return f" cuda_mem={allocated:.2f}/{reserved:.2f}GiB peak={peak:.2f}GiB"

    def evaluate(self, loader, *, log_every_batches=100):
        if isinstance(log_every_batches, bool) or not isinstance(log_every_batches, int) or log_every_batches <= 0:
            raise ValueError("log_every_batches must be a positive integer.")
        self._mode(False)
        weighted_loss = pairs = 0
        metric_totals = {"recall_at_1": 0.0, "recall_at_5": 0.0, "mean_positive_similarity": 0.0}
        metric_batches = 0
        total_batches = len(loader)
        validation_started = time.perf_counter()
        log_interval = log_every_batches
        verbose = log_interval == 1
        window_started = time.perf_counter()
        window_batches = window_pairs = 0
        window_loss = window_data_wait = window_forward = 0.0
        window_start_batch = 1
        print(
            f"[validation] started batches={total_batches} log_every_batches={log_interval}",
            flush=True,
        )
        with torch.no_grad():
            iterator = iter(loader)
            batch_index = 0
            while batch_index < total_batches:
                if verbose:
                    print(
                        f"[validation] batch={batch_index + 1}/{total_batches} waiting_for_batch",
                        flush=True,
                    )
                data_started = time.perf_counter()
                try:
                    raw = next(iterator)
                except StopIteration:
                    break
                batch_index += 1
                data_wait_s = time.perf_counter() - data_started
                if verbose:
                    print(
                        f"[validation] batch={batch_index}/{total_batches} data_ready "
                        f"data_wait_s={data_wait_s:.2f}", flush=True,
                    )
                    print(
                        f"[validation] batch={batch_index}/{total_batches} forward_started",
                        flush=True,
                    )
                forward_started = time.perf_counter()
                with self._autocast():
                    encoded = self._usable(self.alignment_encoder(self._move(raw)))
                self._sync_device()
                forward_s = time.perf_counter() - forward_started
                if verbose:
                    print(
                        f"[validation] batch={batch_index}/{total_batches} forward_completed "
                        f"forward_s={forward_s:.2f}", flush=True,
                    )
                if not encoded.groups:
                    if verbose:
                        print(
                            f"[validation] batch={batch_index}/{total_batches} skipped=no_usable_pairs "
                            f"data_wait_s={data_wait_s:.2f} forward_s={forward_s:.2f}",
                            flush=True,
                        )
                    continue
                with self._autocast():
                    out = self.objective(encoded)
                self._sync_device()
                if not torch.isfinite(out.loss).all():
                    raise FloatingPointError("Non-finite validation contrastive loss detected.")
                n = sum(out.group_batch_sizes.values())
                batch_loss = float(out.loss.float().item())
                weighted_loss += batch_loss * n
                pairs += n
                for name, value in self._metrics(encoded).items():
                    metric_totals[name] += value
                metric_batches += 1
                window_batches += 1
                window_pairs += n
                window_loss += batch_loss * n
                window_data_wait += data_wait_s
                window_forward += forward_s

                if batch_index % log_interval == 0 or batch_index == total_batches:
                    now = time.perf_counter()
                    elapsed = now - validation_started
                    window_elapsed = now - window_started
                    avg_batch_s = window_elapsed / max(window_batches, 1)
                    eta_seconds = avg_batch_s * max(total_batches - batch_index, 0)
                    print(
                        f"[validation] batch={batch_index}/{total_batches} "
                        f"progress={100.0 * batch_index / max(total_batches, 1):.1f}% "
                        f"window={window_start_batch}-{batch_index} "
                        f"loss={window_loss / max(window_pairs, 1):.6f} pairs={window_pairs} "
                        f"data_wait_avg_s={window_data_wait / max(window_batches, 1):.2f} "
                        f"forward_avg_s={window_forward / max(window_batches, 1):.2f} "
                        f"avg_batch_s={avg_batch_s:.2f} elapsed_s={elapsed:.1f} "
                        f"eta_s={eta_seconds:.1f}{self._cuda_memory()}",
                        flush=True,
                    )
                    window_started = time.perf_counter()
                    window_start_batch = batch_index + 1
                    window_batches = window_pairs = 0
                    window_loss = window_data_wait = window_forward = 0.0
        if not pairs:
            raise ValueError("Validation has no directed groups containing at least two pairs.")
        return {
            "loss": weighted_loss / pairs,
            "pairs": pairs,
            **{k: v / metric_batches for k, v in metric_totals.items()},
        }

    def fit(self, train_loader, validation_loader, *, epochs, checkpoint_dir,
            max_steps=None, save_every_steps=0, resume_from=None, log_every_batches=100):
        if epochs <= 0 or (max_steps is not None and max_steps <= 0):
            raise ValueError("epochs and max_steps must be positive.")
        if save_every_steps < 0:
            raise ValueError("save_every_steps cannot be negative.")
        if isinstance(log_every_batches, bool) or not isinstance(log_every_batches, int) or log_every_batches <= 0:
            raise ValueError("log_every_batches must be a positive integer.")
        try:
            batches = len(train_loader)
        except TypeError as exc:
            raise TypeError("train_loader must implement __len__.") from exc
        if batches <= 0:
            raise ValueError("train_loader is empty.")
        steps_per_epoch = math.ceil(batches / self.config.grad_accumulation_steps)
        total_steps = steps_per_epoch * epochs
        if max_steps is not None:
            total_steps = min(total_steps, max_steps)
        self._make_scheduler(total_steps)
        if resume_from is not None:
            self.load_checkpoint(resume_from)

        out_dir = Path(checkpoint_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        metrics_file = out_dir / "metrics.jsonl"
        history = []
        for epoch in range(self.start_epoch, epochs):
            epoch_started = time.perf_counter()
            resume_batch_index = self.resume_batch_index if epoch == self.start_epoch else 0
            self.resume_batch_index = 0
            batch_sampler = getattr(train_loader, "batch_sampler", None)
            set_epoch = getattr(batch_sampler, "set_epoch", None)
            if callable(set_epoch):
                set_epoch(epoch)
            self._mode(True)
            self.optimizer.zero_grad(set_to_none=True)
            loss_sum = pair_sum = 0
            accumulated_pairs = 0
            train_iterator = iter(train_loader)
            index = 0
            log_interval = log_every_batches
            verbose = log_interval == 1
            window_started = time.perf_counter()
            window_batches = window_pairs = 0
            window_loss = window_data_wait = window_forward = 0.0
            window_backward = window_optimizer = 0.0
            window_start_batch = resume_batch_index + 1
            print(
                f"[train] epoch={epoch + 1}/{epochs} started "
                f"batches={batches} log_every_batches={log_interval}",
                flush=True,
            )
            while index < batches:
                if verbose:
                    print(
                        f"[train] epoch={epoch + 1}/{epochs} batch={index + 1}/{batches} "
                        "waiting_for_batch", flush=True,
                    )
                data_started = time.perf_counter()
                try:
                    raw = next(train_iterator)
                except StopIteration:
                    break
                index += 1
                data_wait_s = time.perf_counter() - data_started
                if verbose:
                    print(
                        f"[train] epoch={epoch + 1}/{epochs} batch={index}/{batches} "
                        f"data_ready data_wait_s={data_wait_s:.2f}", flush=True,
                    )
                if index - 1 < resume_batch_index:
                    # Replayed sampler batches restore the deterministic cursor;
                    # do not count their time in the next training progress window.
                    window_started = time.perf_counter()
                    window_start_batch = index + 1
                    continue
                batch_pairs = 0
                if verbose:
                    print(
                        f"[train] epoch={epoch + 1}/{epochs} batch={index}/{batches} forward_started",
                        flush=True,
                    )
                forward_started = time.perf_counter()
                with self._autocast():
                    encoded = self._usable(self.alignment_encoder(self._move(raw)))
                    loss = self.objective(encoded).loss if encoded.groups else None
                self._sync_device()
                forward_s = time.perf_counter() - forward_started
                if verbose:
                    print(
                        f"[train] epoch={epoch + 1}/{epochs} batch={index}/{batches} "
                        f"forward_completed forward_s={forward_s:.2f}", flush=True,
                    )
                backward_started = time.perf_counter()
                if loss is not None:
                    if not torch.isfinite(loss).all():
                        raise FloatingPointError("Non-finite training contrastive loss detected.")
                    n = sum(p.source.pooled_embedding.shape[0] for p in encoded.groups.values())
                    batch_pairs = n
                    self.scaler.scale(loss * n).backward()
                    self._sync_device()
                    backward_s = time.perf_counter() - backward_started
                    accumulated_pairs += n
                    loss_sum += float(loss.detach().float().item()) * n
                    pair_sum += n
                boundary = (index % self.config.grad_accumulation_steps == 0 or index == batches)
                optimizer_s = 0.0
                if boundary and accumulated_pairs:
                    optimizer_started = time.perf_counter()
                    self.scaler.unscale_(self.optimizer)
                    for parameter in self.parameters:
                        if parameter.grad is not None:
                            parameter.grad.div_(accumulated_pairs)
                    grad_norm = torch.nn.utils.clip_grad_norm_(
                        self.parameters, self.config.max_grad_norm
                    )
                    if not torch.isfinite(grad_norm).all():
                        raise FloatingPointError("Non-finite gradient norm detected before optimizer step.")
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                    self.optimizer.zero_grad(set_to_none=True)
                    self.scheduler.step()
                    self._sync_device()
                    optimizer_s = time.perf_counter() - optimizer_started
                    self.global_step += 1
                    accumulated_pairs = 0
                    if (
                        save_every_steps
                        and self.global_step % save_every_steps == 0
                        and index < batches
                    ):
                        self.save_checkpoint(
                            out_dir / "latest.pt",
                            next_epoch=epoch,
                            next_batch_index=index,
                        )
                    if max_steps is not None and self.global_step >= max_steps:
                        stop_after_batch = True
                    else:
                        stop_after_batch = False
                else:
                    stop_after_batch = False

                if loss is None:
                    backward_s = 0.0
                batch_loss_value = float(loss.detach().float().item()) if loss is not None else float("nan")
                window_batches += 1
                window_data_wait += data_wait_s
                window_forward += forward_s
                window_backward += backward_s
                window_optimizer += optimizer_s
                if loss is not None:
                    window_pairs += batch_pairs
                    window_loss += batch_loss_value * batch_pairs

                if index % log_interval == 0 or index == batches or stop_after_batch:
                    now = time.perf_counter()
                    epoch_elapsed = now - epoch_started
                    window_elapsed = now - window_started
                    average_batch = window_elapsed / max(window_batches, 1)
                    eta_seconds = average_batch * max(batches - index, 0)
                    print(
                        f"[train] epoch={epoch + 1}/{epochs} batch={index}/{batches} "
                        f"progress={100.0 * index / max(batches, 1):.1f}% "
                        f"optimizer_step={self.global_step} window={window_start_batch}-{index} "
                        f"loss={window_loss / max(window_pairs, 1):.6f} pairs={window_pairs} "
                        f"data_wait_avg_s={window_data_wait / max(window_batches, 1):.2f} "
                        f"forward_avg_s={window_forward / max(window_batches, 1):.2f} "
                        f"backward_avg_s={window_backward / max(window_batches, 1):.2f} "
                        f"optimizer_avg_s={window_optimizer / max(window_batches, 1):.2f} "
                        f"avg_wall_batch_s={average_batch:.2f} "
                        f"epoch_elapsed={epoch_elapsed:.1f}s eta={eta_seconds:.1f}s "
                        f"lr={self.optimizer.param_groups[0]['lr']:.3e}{self._cuda_memory()}",
                        flush=True,
                    )
                    window_started = time.perf_counter()
                    window_start_batch = index + 1
                    window_batches = window_pairs = 0
                    window_loss = window_data_wait = window_forward = 0.0
                    window_backward = window_optimizer = 0.0
                if stop_after_batch:
                    break
            if pair_sum == 0:
                raise ValueError("Training epoch has no groups containing at least two aligned pairs.")
            validation = self.evaluate(validation_loader, log_every_batches=log_every_batches)
            record = {
                "epoch": epoch + 1, "global_step": self.global_step,
                "learning_rate": self.optimizer.param_groups[0]["lr"],
                "train": {"loss": loss_sum / max(pair_sum, 1), "pairs": pair_sum},
                "validation": validation,
            }
            history.append(record)
            with metrics_file.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, sort_keys=True) + "\n")
            improved = validation["loss"] < self.best_validation_loss
            if improved:
                self.best_validation_loss = float(validation["loss"])
            self.save_checkpoint(out_dir / "latest.pt", next_epoch=epoch + 1, next_batch_index=0)
            if improved:
                self.save_checkpoint(out_dir / "best.pt", next_epoch=epoch + 1, next_batch_index=0)
            if max_steps is not None and self.global_step >= max_steps:
                break
        return history
