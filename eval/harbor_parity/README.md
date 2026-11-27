# Harbor parity runs (original side)

This branch (`harbor-parity`) is used to compare the original MedXpertQA harness with the
[Harbor adapter](https://github.com/harbor-index/adapters) for MedXpertQA-MM.

## What differs from upstream

- `eval/model/api_agent.py`: one extra branch. When the model name equals
  `MEDXPERTQA_PARITY_MODEL`, the client is built from `OPENAI_API_KEY` and
  `OPENAI_BASE_URL`. Requests, retries and parameters are untouched.
- `eval/harbor_parity/`: this directory. Nothing else is changed; `main.py`, `utils.py`
  and `config/` are upstream's.

## Files

- `run_original.py`: runs upstream's `complete_item` (zero-shot CoT, `answer_cleansing`,
  `set_correctness`) on the questions listed in an ID file.
- `parity_ids.txt`: the 201 MM question IDs of the Harbor parity subset (10% of every
  `medical_task` x `question_type` stratum, seed 42; `--split parity` in the adapter).
- `requirements.txt`: upstream's pinned packages plus `huggingface_hub` for the images.

## Run

```bash
cd eval
pip install -r harbor_parity/requirements.txt
export OPENAI_API_KEY=...             # and OPENAI_BASE_URL for another OpenAI-compatible endpoint
python harbor_parity/run_original.py --model <model id> --run-name run1
python harbor_parity/run_original.py --model <model id> --run-name run2
python harbor_parity/run_original.py --model <model id> --run-name run3
```

The first run downloads `images.zip` from the HuggingFace dataset into `eval/images/`.
Each run writes `outputs/harbor_parity/<model>/<run-name>/result.json` (accuracy, per-question
correctness) and `medxpertqa_mm_output.jsonl` (upstream's output format).

Options: `--num-threads` (default 8), `--temperature` (default 0, as `scripts/run.sh`),
`--max-retries` (default 2; re-runs questions that upstream recorded as
`No answer provided.` after 10 failed requests), `--limit N` for a quick check.

If the endpoint rejects one of upstream's request parameters or the model needs a larger
token limit, set `MEDXPERTQA_PARITY_DROP_PARAMS=logprobs,temperature`,
`MEDXPERTQA_PARITY_TOKEN_PARAM=max_completion_tokens` and/or
`MEDXPERTQA_PARITY_MAX_TOKENS=8192`, and pass the same values to the Harbor agent
(`--ak drop_params=logprobs,temperature --ak token_param=max_completion_tokens --ak max_tokens=8192`).

## Harbor side

See the adapter README (`src/medxpertqa-mm/README.md`, section "Comparison with Original
Benchmark (Parity)").
