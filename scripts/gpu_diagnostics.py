#!/usr/bin/env python3
"""Dev-only adapter reload checks and fresh LR pilots. Run through Slurm."""
import argparse
import gc
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import random
import sys

from analyze_saved_runs import read_jsonl, metrics, write_csv
from notebook_functions import load_functions
from training_interventions import make_batches
from training_phases import phase_plan, optimizer_steps

MODEL = "google/gemma-3-4b-it"


def args_parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["preflight", "reload-check", "train"])
    p.add_argument("--data", type=Path, default=Path("midi_manifests"))
    p.add_argument("--manifest-dir", type=Path, help="Alternate training manifests; dev and model revision still come from --data")
    p.add_argument("--epoch-manifests", type=Path, nargs="+", help="One training JSONL per epoch, for a fixed curriculum")
    p.add_argument("--notebook", type=Path, default=Path("CS_577.ipynb"))
    p.add_argument("--output", type=Path, default=Path("experiments/dev_pilot"))
    p.add_argument("--local-model", type=Path, help="Exact pinned HF snapshot, including tokenizer")
    p.add_argument("--target", choices=["Arabic_UAE", "Javanese"], default="Javanese")
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--conditions", nargs="+", default=["target_only", "target_plus_multilingual"],
                   choices=["target_only", "target_repetition", "target_plus_one", "target_plus_multilingual",
                            "multilingual_target76", "multilingual_target88", "multilingual_related50",
                            "target_repeat150", "additive_multilingual", "additive_related", "multilingual_target_finish"])
    p.add_argument("--learning-rates", type=float, nargs="+", default=[2e-4, 1e-4, 5e-5])
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--epoch-learning-rates", type=float, nargs="+")
    p.add_argument("--reset-optimizer-epochs", type=int, nargs="+", default=[])
    p.add_argument("--batching", choices=["random", "balanced", "paired"], default="random")
    p.add_argument("--objective", choices=["sft", "discriminative"], default="sft")
    p.add_argument("--deterministic", action="store_true")
    p.add_argument("--notebook-gpu", action="store_true", help="Run in an already allocated single-GPU notebook runtime")
    return p


def main(args):
    if args.epoch_learning_rates is not None and len(args.learning_rates) != 1:
        raise ValueError("An epoch learning-rate plan requires exactly one base learning rate")
    for base_lr in args.learning_rates:
        phase_plan(args.epochs, base_lr, args.epoch_learning_rates, args.reset_optimizer_epochs)
    from huggingface_hub import get_token, hf_hub_download
    revision = (args.data / "gemma3/model_revision.txt").read_text().strip()
    if args.local_model:
        if not (args.local_model / "config.json").is_file():
            raise SystemExit("Local checkpoint is missing config.json")
        source, kwargs = str(args.local_model), {"local_files_only": True}
    else:
        if not get_token():
            raise SystemExit("Gemma access unavailable. Run hf auth login locally, or supply --local-model. Do not paste a token into chat or commit it.")
        hf_hub_download(MODEL, "config.json", revision=revision)
        source, kwargs = MODEL, {"revision": revision}
    if args.mode == "preflight":
        print(json.dumps(dict(model=source, revision=revision, config_access=True)))
        return
    if not os.environ.get("SLURM_JOB_ID") and not args.notebook_gpu:
        raise SystemExit("Submit this script with slurm/gemma_diagnostics.sbatch; do not run models on the front node.")
    import torch
    import torch.nn.functional as F
    from transformers import AutoTokenizer, BitsAndBytesConfig, Gemma3ForConditionalGeneration, set_seed
    from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise SystemExit("This pilot requires exactly one allocated CUDA GPU")
    if args.deterministic:
        if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
            raise SystemExit("Set CUBLAS_WORKSPACE_CONFIG=:4096:8 before starting Python")
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16
    tokenizer = AutoTokenizer.from_pretrained(source, **kwargs)
    ns = load_functions(args.notebook,
        ["example_prompt", "encode_prompt", "encode_labels", "completion_logits", "classify_rows"],
        {"torch": torch, "F": F, "LABELS": ("literal", "figurative"), "MAX_PROMPT_TOKENS": 512})
    label_ids = ns["encode_labels"](tokenizer)
    dev = read_jsonl(args.data / f"{args.target}_dev.jsonl")
    environment = dict(model=source, expected_revision=revision,
        local_checkpoint_revision_verified=False if args.local_model else True,
        gpu=torch.cuda.get_device_name(), compute_dtype=str(dtype),
        allocator=os.environ.get("PYTORCH_ALLOC_CONF", "default"),
        label_ids=label_ids, label_token_counts={k: len(v) for k, v in label_ids.items()},
        packages={p: version(p) for p in ("torch", "transformers", "peft", "accelerate", "bitsandbytes")},
        notebook_sha256=hashlib.sha256(args.notebook.read_bytes()).hexdigest(),
        runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    environment.update(deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
        gpu_total_memory_gib=torch.cuda.get_device_properties(0).total_memory/2**30,
        slurm_job_id=os.environ.get("SLURM_JOB_ID"), slurm_nodes=os.environ.get("SLURM_JOB_NODELIST"),
        cublas_workspace=os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        cuda_version=torch.version.cuda,
        phase_implementation_sha256=hashlib.sha256(Path(__file__).with_name("training_phases.py").read_bytes()).hexdigest(),
        batching_implementation_sha256=hashlib.sha256(Path(__file__).with_name("training_interventions.py").read_bytes()).hexdigest())
    args.output.mkdir(parents=True, exist_ok=True)

    def load_base(prepare):
        quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                  bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=dtype)
        base = Gemma3ForConditionalGeneration.from_pretrained(source, **kwargs, quantization_config=quant,
                    device_map={"": 0}, torch_dtype=dtype, attn_implementation="sdpa")
        base.config.use_cache = False
        if prepare:
            base = prepare_model_for_kbit_training(base, use_gradient_checkpointing=False)
        return base

    def evaluate(model, directory):
        rows = ns["classify_rows"](model, tokenizer, label_ids, dev)
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "dev_sentence_predictions.jsonl").write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
        scores = metrics(rows)
        (directory / "dev_sentence_metrics.json").write_text(json.dumps(scores, indent=2) + "\n")
        return rows, scores

    def check_logit_positions(model):
        prefix = ns["encode_prompt"](tokenizer, dev[0])
        model.eval()
        with torch.inference_mode():
            for ids in label_ids.values():
                x = torch.tensor([prefix + ids], device=model.get_input_embeddings().weight.device)
                full = model(input_ids=x, use_cache=False).logits[0, len(prefix)-1:-1].float()
                selected = ns["completion_logits"](model, prefix, ids)
                # BF16 GEMMs with different output shapes can differ by a few ULPs.
                # This checks causal positions, not bitwise equality across kernels.
                torch.testing.assert_close(selected, full, rtol=.02, atol=.125)
                print("logit_position_check", dict(label_tokens=len(ids),
                      max_abs_difference=(selected-full).abs().max().item()), flush=True)

    if args.mode == "reload-check":
        summaries = []
        for condition in args.conditions:
            destination = args.output / args.target / str(args.seed) / condition / "reload_check"
            destination.mkdir(parents=True, exist_ok=False)
            (destination / "environment.json").write_text(json.dumps(environment, indent=2) + "\n")
            adapter = args.data / "gemma3" / args.target / str(args.seed) / condition / "adapter"
            variants = {}
            for variant, prepare in [("archived_test_loading", False), ("matched_training_loading", True)]:
                base = load_base(prepare)
                model = PeftModel.from_pretrained(base, str(adapter), is_trainable=False)
                check_logit_positions(model)
                rows, scores = evaluate(model, destination / variant)
                variants[variant] = rows
                summaries.append(dict(target=args.target, seed=args.seed, condition=condition, variant=variant,
                    peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30, **scores))
                del model, base
                gc.collect()
                torch.cuda.empty_cache()
            a, b = variants.values()
            saved = read_jsonl(adapter.parent / "dev_sentence_predictions.jsonl")
            assert [(r["language"], r["idiom_key"], r["label"]) for r in saved] == [
                (r["language"], r["idiom_key"], r["label"]) for r in b]
            comparison = dict(flips=sum(x["prediction"] != y["prediction"] for x, y in zip(a, b)),
                max_score_difference=max(abs(x["label_scores"][label]-y["label_scores"][label])
                                         for x, y in zip(a, b) for label in label_ids),
                matched_loading_flips_vs_archived_dev=sum(x["prediction"] != y["prediction"] for x, y in zip(saved, b)),
                archived_dev_metrics=metrics(saved))
            (destination / "comparison.json").write_text(json.dumps(comparison, indent=2) + "\n")
            print(condition, comparison, flush=True)
        write_csv(args.output / "reload_summary.csv", summaries)
        return

    all_results = []
    for condition in args.conditions:
        train_path = (args.manifest_dir or args.data) / f"{args.target}_{args.seed}_{condition}.jsonl"
        train_paths = args.epoch_manifests or [train_path] * args.epochs
        if len(train_paths) != args.epochs:
            raise ValueError("Provide exactly one training manifest per epoch")
        epoch_rows = [read_jsonl(p) for p in train_paths]
        if any(not rows for rows in epoch_rows):
            raise ValueError("Training manifests must not be empty")
        epoch_encoded = [[(ns["encode_prompt"](tokenizer, r), label_ids[r["label"]]) for r in rows]
                         for rows in epoch_rows]
        for lr in args.learning_rates:
            epoch_lrs, reset_epochs = phase_plan(args.epochs, lr, args.epoch_learning_rates, args.reset_optimizer_epochs)
            config = dict(target=args.target, seed=args.seed, condition=condition, learning_rate=lr,
                          epochs=args.epochs, batch_size=8, rank=8, alpha=16, dropout=.05,
                          weight_decay=.01, max_grad_norm=1., schedule="per_epoch" if args.epoch_learning_rates is not None else "constant",
                          epoch_learning_rates=epoch_lrs, reset_optimizer_epochs=reset_epochs,
                          batching=args.batching, objective=args.objective, deterministic=args.deterministic,
                          train_sha256=hashlib.sha256(train_path.read_bytes()).hexdigest(),
                          dev_sha256=hashlib.sha256((args.data / f"{args.target}_dev.jsonl").read_bytes()).hexdigest(),
                          environment=environment)
            config["epoch_manifests"] = [dict(path=str(p), sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
                                             rows=len(rows)) for p, rows in zip(train_paths, epoch_rows)]
            fingerprint = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:12]
            destination = args.output / args.target / str(args.seed) / condition / f"lr_{lr:g}_{fingerprint}"
            # Refuse to mix fresh runs with partially completed or old results.
            destination.mkdir(parents=True, exist_ok=False)
            (destination / "config.json").write_text(json.dumps(config, indent=2) + "\n")
            set_seed(args.seed)
            base = load_base(False)
            base = prepare_model_for_kbit_training(base, use_gradient_checkpointing=True,
                        gradient_checkpointing_kwargs={"use_reentrant": False})
            # Match the notebook: seed immediately before adapter initialization.
            set_seed(args.seed)
            model = get_peft_model(base, LoraConfig(r=8, lora_alpha=16, lora_dropout=.05, bias="none",
                task_type="CAUSAL_LM", target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
                exclude_modules=r".*vision_tower.*"))
            trainable = [p for p in model.parameters() if p.requires_grad]
            init_hash = hashlib.sha256()
            for name, parameter in model.named_parameters():
                if parameter.requires_grad:
                    init_hash.update(name.encode())
                    init_hash.update(parameter.detach().float().cpu().numpy().tobytes())
            (destination / "initialization.json").write_text(json.dumps(dict(
                trainable_sha256=init_hash.hexdigest(),
                cpu_rng_sha256=hashlib.sha256(torch.get_rng_state().numpy().tobytes()).hexdigest(),
                cuda_rng_sha256=hashlib.sha256(torch.cuda.get_rng_state().cpu().numpy().tobytes()).hexdigest()), indent=2)+"\n")
            optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=.01)
            rng, logs, batch_logs = random.Random(args.seed), [], []
            for epoch in range(1, args.epochs + 1):
                epoch_lr = epoch_lrs[epoch-1]
                reset_optimizer = epoch in reset_epochs
                if reset_optimizer:
                    optimizer = torch.optim.AdamW(trainable, lr=epoch_lr, weight_decay=.01)
                else:
                    for group in optimizer.param_groups:
                        group["lr"] = epoch_lr
                steps_before = optimizer_steps(optimizer)
                rows, encoded = epoch_rows[epoch-1], epoch_encoded[epoch-1]
                model.train()  # Evaluation switches to eval mode; restore dropout for every epoch.
                batches = make_batches(rows, rng, args.batching)
                losses = []
                for step, batch in enumerate(batches, 1):
                    optimizer.zero_grad(set_to_none=True)
                    for index in batch:
                        prefix, ids = encoded[index]
                        if args.objective == "sft":
                            logits = ns["completion_logits"](model, prefix, ids)
                            loss = F.cross_entropy(logits, torch.tensor(ids, device=logits.device))
                        else:
                            candidate_scores = []
                            for candidate in ["literal", "figurative"]:
                                candidate_ids = label_ids[candidate]
                                logits = ns["completion_logits"](model, prefix, candidate_ids)
                                candidate_scores.append(-F.cross_entropy(logits,
                                    torch.tensor(candidate_ids, device=logits.device)))
                            scores = torch.stack(candidate_scores).unsqueeze(0)
                            loss = F.cross_entropy(scores, torch.tensor(
                                [int(rows[index]["label"] == "figurative")], device=scores.device))
                        if not torch.isfinite(loss):
                            raise FloatingPointError("Non-finite training loss")
                        (loss / len(batch)).backward()
                        losses.append(loss.detach().item())
                        if args.objective == "discriminative":
                            del candidate_scores, scores
                    torch.nn.utils.clip_grad_norm_(trainable, 1., error_if_nonfinite=True)
                    optimizer.step()
                    batch_logs.append(dict(epoch=epoch, step=step, indices=batch,
                        literal=sum(rows[i]["label"]=="literal" for i in batch),
                        figurative=sum(rows[i]["label"]=="figurative" for i in batch),
                        loss=sum(losses[-len(batch):])/len(batch)))
                checkpoint = destination / f"epoch_{epoch}"
                _, scores = evaluate(model, checkpoint)
                model.save_pretrained(checkpoint / "adapter")
                log = dict(target=args.target, seed=args.seed, condition=condition, lr=epoch_lr, epoch=epoch,
                    optimizer_reset=reset_optimizer, optimizer_steps_before=steps_before,
                    optimizer_steps_after=optimizer_steps(optimizer),
                    batching=args.batching, objective=args.objective,
                    train_loss=sum(losses)/len(losses), prompt_tokens_per_epoch=sum(len(p) for p, _ in encoded),
                    peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30,
                    **scores)
                logs.append(log)
                all_results.append(log)
                (destination / "epochs.json").write_text(json.dumps(logs, indent=2) + "\n")
                (destination / "batches.json").write_text(json.dumps(batch_logs, indent=2) + "\n")
                write_csv(args.output / "pilot_summary.csv", all_results)
                print(log, flush=True)
            del model, base, optimizer, trainable, logits, loss
            gc.collect()
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main(args_parser().parse_args())
