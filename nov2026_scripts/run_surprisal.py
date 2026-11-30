"""Run the surprisal experiment on every base-model input file and scale with one model.

Loads the model once and, for every <exp>_input_forbasemodels.jsonl in --in-dir (mainexp,
normexp), runs surprisal_script.py once per scale (likely, probable, typical, often): the
surprisal of the target after each of the scale's four interventions, e.g.
"In general, when X, it is " + "very unlikely that" + " Y happens."
The "often" interventions are bare adverbs ("very rarely" ... "very often"), so that scale reads
the <exp>_input_forbasemodels_often.jsonl sibling, whose contexts end without "it is ". The other
three scales read the file without _often.

Layout of --out-dir:
  raw/<exp>_<scale>.jsonl          output of surprisal_script.py, e.g. raw/mainexp_typical.jsonl
  processed/<exp>_<scale>.jsonl    the same lines with choice added (forced_choice/postprocess.py:
                                   the intervention under which the target is least surprising,
                                   per token)
  run_config.json                  arguments, jobs and library versions of the last run

Every input file is checked against its scale before the model is loaded. A job whose raw output
is already complete (same number of lines as the input) is not run again, so the script can be
restarted after a crash. A partial raw output is an error unless --overwrite is passed
(surprisal_script.py appends, so rerunning it would duplicate lines).

Run from the repo root, e.g. via nov2026_scripts/run_surprisal_deepseek_v4_flash_base.sh, or:
    python -m nov2026_scripts.run_surprisal --model-name /models/DeepSeek-V4-Flash-Base \
        --backend vllm --tensor-parallel-size 4 --batch-size 500 \
        --out-dir data/output/surprisal_DeepSeek-V4-Flash-Base
"""

import argparse
import datetime
import glob
import json
import os

import jsonlines as jsonl

from forced_choice import postprocess
from nov2026_scripts.run_forced_choice import count_lines, library_versions
from surprisal_script import make_sentence, run_inference
from tools.load_model import add_model_args, exit_cleanly, load_model
from tools.variables import SCALES

BASE_SUFFIX = "_input_forbasemodels"


def input_for(base_path: str, scale: str) -> str:
    """The input file a scale reads: the _often sibling for "often", else the file itself."""
    return base_path.replace(".jsonl", "_often.jsonl") if scale == "often" else base_path


def find_jobs(in_dir: str, experiments: list[str] | None, scales: list[str]) -> list[tuple]:
    """(experiment, scale, input path) for every base-model input file and scale."""
    bases = sorted(glob.glob(os.path.join(in_dir, f"*{BASE_SUFFIX}.jsonl")))
    by_exp = {os.path.basename(p)[:-len(f"{BASE_SUFFIX}.jsonl")]: p for p in bases}
    if experiments:
        missing = set(experiments) - set(by_exp)
        if missing:
            raise ValueError(f"--experiments not found in {in_dir}: {sorted(missing)} "
                             f"(found {sorted(by_exp)})")
        by_exp = {e: by_exp[e] for e in experiments}
    if not by_exp:
        raise ValueError(f"No *{BASE_SUFFIX}.jsonl files in {in_dir}")
    jobs = []
    for exp, base_path in by_exp.items():
        for scale in scales:
            in_path = input_for(base_path, scale)
            if not os.path.exists(in_path):
                raise ValueError(f"--scale {scale} for {exp} needs {in_path}, which does not exist")
            jobs.append((exp, scale, in_path))
    return jobs


def check_input(in_path: str, scale: str) -> int:
    """Build every line's Sentence for this scale (as the run will), so a file paired with the
    wrong scale or a malformed line fails now rather than after the model has loaded."""
    n = 0
    with jsonl.open(in_path, "r") as reader:
        for obj in reader:
            make_sentence(obj, scale)
            n += 1
    if not n:
        raise ValueError(f"{in_path} is empty")
    return n


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_model_args(ap)
    ap.add_argument("--in-dir", default="data/input/for_llm_inference")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--experiments", nargs="*", default=None,
                    help="Only these experiments, e.g. mainexp (default: every "
                         f"<exp>{BASE_SUFFIX}.jsonl in --in-dir)")
    ap.add_argument("--scales", nargs="*", choices=list(SCALES), default=list(SCALES),
                    help=f"Only these scales (default: all of {list(SCALES)})")
    ap.add_argument("--batch-size", type=int, default=500,
                    help="Input lines per vLLM call (default: 500; each line is scored 5 times: "
                         "the bare target plus one per intervention)")
    ap.add_argument("--overwrite", action="store_true",
                    help="Delete existing raw outputs and run every job again")
    args = ap.parse_args()

    jobs = find_jobs(args.in_dir, args.experiments, args.scales)
    for _, scale, in_path in jobs:  # before loading the model
        check_input(in_path, scale)
    raw_dir = os.path.join(args.out_dir, "raw")
    processed_dir = os.path.join(args.out_dir, "processed")
    os.makedirs(raw_dir, exist_ok=True)
    os.makedirs(processed_dir, exist_ok=True)

    def out_name(exp, scale):
        return f"{exp}_{scale}.jsonl"

    todo = []
    for exp, scale, in_path in jobs:
        raw_path = os.path.join(raw_dir, out_name(exp, scale))
        n_in = count_lines(in_path)
        n_out = count_lines(raw_path) if os.path.exists(raw_path) else 0
        if n_out and args.overwrite:
            os.remove(raw_path)
            n_out = 0
        if n_out == n_in:
            print(f"done already: {raw_path} ({n_out} lines)")
        elif n_out:
            raise ValueError(f"{raw_path} has {n_out} of {n_in} lines (a crashed run?). Pass "
                             "--overwrite to start again, or delete that file")
        else:
            todo.append((in_path, scale, raw_path))
    print(f"{len(todo)} of {len(jobs)} jobs to run: "
          f"{[os.path.basename(r) for _, _, r in todo]}")

    config = dict(vars(args))
    config.update(started=datetime.datetime.now().isoformat(timespec="seconds"),
                  versions=library_versions(),
                  jobs={out_name(e, s): os.path.basename(p) for e, s, p in jobs})
    with open(os.path.join(args.out_dir, "run_config.json"), "w") as f:
        json.dump(config, f, indent=2)

    if todo:
        model = load_model(args)
        # One scored string, so the log shows what the model sees (BOS, spacing, tokenization).
        in_path, scale, _ = todo[0]
        with jsonl.open(in_path, "r") as reader:
            sentence = make_sentence(next(iter(reader)), scale)
        example = model.join_context_and_target(
            sentence.context,
            model.join_context_and_target(sentence.interventions[0].text, sentence.intervened_target))
        ids = model.tokenizer(example)["input_ids"]  # as both backends encode it
        print(f"Example ({scale}): {example!r}\n  tokens: {model.tokenizer.convert_ids_to_tokens(ids)}")
        for in_path, scale, raw_path in todo:
            print(f"\n=== {os.path.basename(in_path)} (scale: {scale}) -> {raw_path}", flush=True)
            run_inference(in_path=in_path, out_path=raw_path, mol=model,
                          batch_size=args.batch_size, scale=scale)
        model.shutdown()  # free the GPU before postprocessing (see exit_cleanly)

    incomplete = []
    for exp, scale, in_path in jobs:
        name = out_name(exp, scale)
        postprocess.run(in_path=os.path.join(raw_dir, name),
                        out_path=os.path.join(processed_dir, name), force=True)
        n_in = count_lines(in_path)
        n_raw = count_lines(os.path.join(raw_dir, name))
        n_processed = count_lines(os.path.join(processed_dir, name))
        if not n_in == n_raw == n_processed:
            incomplete.append(f"{name}: input {n_in}, raw {n_raw}, processed {n_processed} lines")

    # The exit code reflects the outputs, so a sequential runner reports real failures only.
    if incomplete:
        print("INCOMPLETE OUTPUTS:\n  " + "\n  ".join(incomplete), flush=True)
        return 1
    print(f"All {len(jobs)} jobs complete.", flush=True)
    return 0


if __name__ == "__main__":
    exit_cleanly(code=main())  # the model is already shut down inside main()
