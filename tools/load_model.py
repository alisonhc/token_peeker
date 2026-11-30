"""Command-line options and model loading shared by surprisal_script.py and forced_choice_script.py."""

import argparse
import os
import sys


def add_model_args(ap: argparse.ArgumentParser) -> None:
    # eg '/public/hf/models/mistralai/Mistral-7B-v0.1'
    ap.add_argument("--model-name", required=False, default=None)
    # e.g. "Mistral7B"
    ap.add_argument("--model-nickname", required=False, default=None)
    ap.add_argument("--backend", choices=["hf", "vllm"], default="hf",
                    help="hf: transformers forward pass (default). vllm: vLLM prompt_logprobs")

    hf = ap.add_argument_group("hf backend")
    hf.add_argument("--load-in-8bit", action=argparse.BooleanOptionalAction, default=True,
                    help="Load the model in 8-bit with bitsandbytes (default). Use --no-load-in-8bit "
                         "for bf16 weights, e.g. to compare against --backend vllm")

    v = ap.add_argument_group("vllm backend")
    v.add_argument("--tensor-parallel-size", type=int, default=1, help="Number of GPUs (default: 1)")
    v.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    v.add_argument("--max-model-len", type=int, default=4096,
                   help="Max sequence length vLLM reserves memory for (default: 4096)")
    v.add_argument("--dtype", default="auto",
                   help="vLLM dtype (default: auto, i.e. the checkpoint's torch_dtype, bf16 for most models)")
    v.add_argument("--seed", type=int, default=0)
    v.add_argument("--language-model-only", action="store_true",
                   help="Skip the vision/audio encoders of a multimodal checkpoint (e.g. Gemma 3/4); "
                        "only text is sent")
    v.add_argument("--batch-invariant", action="store_true",
                   help="Set VLLM_BATCH_INVARIANT=1 so results don't depend on batch composition "
                        "(slower, not supported on every GPU/model)")


def exit_cleanly(model=None, code: int = 0):
    """End the process once all output files are written and closed.

    Shuts the model down explicitly (for vLLM: its engine process), then exits with os._exit,
    skipping Python's interpreter teardown. With vLLM that teardown can abort the process after
    the work is finished (exit code 134: "terminate called without an active exception" or
    "Fatal Python error: PyEval_SaveThread"), which made finished runs look failed.
    Only call this after every file has been closed: os._exit does not run cleanup handlers.
    """
    if model is not None:
        model.shutdown()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)


def load_model(args, **extra):
    """Build a ModelOfLanguage (hf) or VLLMModelOfLanguage (vllm) from parsed args.

    `extra` is passed to the vLLM model only (e.g. max_length for the surprisal script).
    """
    path_to_use = args.model_name if args.model_name and 'public' in args.model_name else None
    common = dict(path=path_to_use, nickname=args.model_nickname, name=args.model_name)
    if args.backend == "hf":
        from tools.model_of_language import ModelOfLanguage
        return ModelOfLanguage(load_in_8bit=args.load_in_8bit, **common)
    from tools.vllm_model_of_language import VLLMModelOfLanguage
    return VLLMModelOfLanguage(
        tensor_parallel_size=args.tensor_parallel_size,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=args.max_model_len,
        dtype=args.dtype,
        seed=args.seed,
        batch_invariant=args.batch_invariant,
        **({"language_model_only": True} if args.language_model_only else {}),
        **extra,
        **common,
    )
