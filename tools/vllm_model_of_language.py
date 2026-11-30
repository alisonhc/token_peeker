"""vLLM backend for ModelOfLanguage.

Same scoring as the HF backend (tools/model_of_language.py): surprisal of the tokens already in
the input, -log p(token_i | tokens_<i), read from vLLM's prompt_logprobs instead of a
transformers forward pass. To keep the scored tokens identical to the HF backend, text is
tokenized here with the same HF tokenizer and passed to vLLM as token ids, so vLLM never
tokenizes (or adds a BOS token) itself.

Settings that matter for the numbers:
  - logprobs_mode="raw_logprobs": log_softmax of the raw logits, before temperature/top-p etc.
  - prompt_logprobs=0: only the logprob of the actual prompt token at each position.
  - enable_prefix_caching=False: positions read from the prefix cache are not recomputed, so
    keep every prompt token going through the model.
"""

import os

from tools.model_of_language import ModelOfLanguage, Sentence


class VLLMModelOfLanguage(ModelOfLanguage):
    backend = "vllm"

    def __init__(self, nickname: str = None, name: str = None, path: str = None,
                 tensor_parallel_size: int = 1, gpu_memory_utilization: float = 0.9,
                 max_model_len: int | None = 4096, dtype: str = "auto", seed: int = 0,
                 max_length: int = 1024, batch_invariant: bool = False, **llm_kwargs):
        # env vars must be set before vllm is imported
        if batch_invariant:
            os.environ["VLLM_BATCH_INVARIANT"] = "1"
        # We never sample (only prompt_logprobs are used), so skip FlashInfer's sampling kernel:
        # it is compiled with nvcc on first use, which fails on pods without the CUDA toolkit.
        # vLLM falls back to its PyTorch sampler. Export VLLM_USE_FLASHINFER_SAMPLER=1 to override.
        os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
        self.llm_kwargs = dict(
            tensor_parallel_size=tensor_parallel_size,
            gpu_memory_utilization=gpu_memory_utilization,
            max_model_len=max_model_len,
            dtype=dtype,
            seed=seed,
            enable_prefix_caching=False,
            logprobs_mode="raw_logprobs",
            **llm_kwargs,
        )
        # truncation length for the surprisal script, same as the HF backend's hardcoded 1024
        self.max_length = max_length
        super().__init__(nickname=nickname, name=name, path=path)

    def load_model(self):
        from vllm import LLM
        print(f"vLLM settings: {self.llm_kwargs}")
        return LLM(model=self.model_key, tokenizer=self.model_key, **self.llm_kwargs)

    def shutdown(self) -> None:
        """Stop vLLM's engine process now, while Python is fully running.

        Left to interpreter exit, vLLM's teardown can abort the process ("terminate called
        without an active exception", "Fatal Python error: PyEval_SaveThread"), giving exit
        code 134 after all the work is done. See tools.load_model.exit_cleanly.
        """
        engine_core = getattr(getattr(self.model, "llm_engine", None), "engine_core", None)
        if engine_core is not None and hasattr(engine_core, "shutdown"):
            engine_core.shutdown()

    def token_surprisals(self, id_lists: list[list[int]]) -> list[list[float]]:
        """Surprisal of every token after the first, for each token-id sequence.

        Element k of each returned list is the surprisal of token k+1, i.e. the same
        alignment as the HF backend's `surprisals` tensor (length len(ids) - 1).
        """
        from vllm import SamplingParams
        from vllm.inputs import TokensPrompt

        params = SamplingParams(max_tokens=1, temperature=0.0, prompt_logprobs=0, detokenize=False)
        outputs = self.model.generate(
            [TokensPrompt(prompt_token_ids=ids) for ids in id_lists], params, use_tqdm=False
        )
        results = []
        for ids, out in zip(id_lists, outputs):
            plp = out.prompt_logprobs  # one {token_id: Logprob} per position, None for the first
            assert len(plp) == len(ids), (len(plp), len(ids))
            results.append([-plp[i][ids[i]].logprob for i in range(1, len(ids))])
        return results

    def _encode(self, text: str) -> list[int]:
        # same call as the HF backend's batch tokenization (add_special_tokens defaults to True)
        return self.tokenizer(text, truncation=True, max_length=self.max_length)["input_ids"]

    def get_measures_at_target_tokens(
        self,
        targets: list[str],
        contexts: list[str],
        n_relevant_tokens_from_last: int,
        original_intervention_index: int = 0,  # unused, as in the HF backend
    ):
        inputs = [self.join_context_and_target(c, t) for c, t in zip(contexts, targets)]
        id_lists = [self._encode(x) for x in inputs]
        return {"surprisal": [last_n(s, n_relevant_tokens_from_last)
                              for s in self.token_surprisals(id_lists)]}

    def get_measures_for_sentences(self, sentences: list[Sentence]) -> list[Sentence]:
        """Score all sentences (and all their interventions) in one vLLM call.

        Same targets and measure tokens as ModelOfLanguage.get_measures_for_sentence, except that
        first_token_after_root_from_right (spaCy, not written to the output) is not computed.
        """
        id_lists, n_tokens, owners = [], [], []
        for si, sentence in enumerate(sentences):
            # Note added the target.strip() bc input data format (as in the HF backend)
            targets = [sentence.target.strip()] + [
                self.join_context_and_target(i.text, sentence.intervened_target)
                for i in sentence.interventions
            ] if sentence.interventions else [sentence.target]
            if sentence.measure_tokens is None:
                sentence.measure_tokens = self.get_common_tokens(sentence.target, sentence.intervened_target)
            for target in targets:
                id_lists.append(self._encode(self.join_context_and_target(sentence.context, target)))
                n_tokens.append(len(sentence.measure_tokens))
                owners.append(si)

        surprisals = [last_n(s, n) for s, n in zip(self.token_surprisals(id_lists), n_tokens)]

        per_sentence: list[list[list[float]]] = [[] for _ in sentences]
        for si, s in zip(owners, surprisals):
            per_sentence[si].append(s)
        for sentence, measures in zip(sentences, per_sentence):
            sentence.target_measures = {"surprisal": measures[0]}
            for i, intervention in enumerate(sentence.interventions or []):
                intervention.measures = {"surprisal": measures[i + 1]}
        return sentences

    def get_measures_for_sentence(self, sentence: Sentence):
        return self.get_measures_for_sentences([sentence])[0]


def last_n(surprisals: list[float], n: int) -> list[float]:
    """The last n surprisals, sliced exactly like the HF backend (start clamped at 0)."""
    end = len(surprisals)
    return surprisals[max(0, end - n):end]
