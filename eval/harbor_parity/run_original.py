"""Run the original MedXpertQA harness on a fixed list of MM questions (Harbor parity).

This is a driver around the unmodified upstream code: every question goes through
``main.complete_item`` (zero-shot CoT, two turns, ``utils.answer_cleansing``,
``main.set_correctness``) with ``model.APIAgent``. The only upstream change on this branch
is the extra branch in ``model/api_agent.py`` that builds the client from the environment
for the model named in ``MEDXPERTQA_PARITY_MODEL``.

    cd eval
    export OPENAI_API_KEY=...            # and OPENAI_BASE_URL for another endpoint
    python harbor_parity/run_original.py --model <model id> --run-name run1

Options that deviate from upstream (use only together with the same agent kwargs on the
Harbor side):
    MEDXPERTQA_PARITY_DROP_PARAMS=logprobs,seed      omit request fields
    MEDXPERTQA_PARITY_TOKEN_PARAM=max_completion_tokens   rename the token limit
    MEDXPERTQA_PARITY_MAX_TOKENS=8192                change the token limit

Upstream records a request that failed 10 times as the response "No answer provided." and
scores it as incorrect. Such questions are run again here (``--max-retries``, default 2),
which is what ``harbor run --max-retries 2`` does for the trials that fail that way.
"""

import argparse
import copy
import json
import os
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
NO_ANSWER = "No answer provided."


def ensure_images() -> None:
    """Upstream reads images from eval/images/<name>; fetch images.zip if they are missing."""
    image_dir = EVAL_DIR / "images"
    if image_dir.is_dir() and any(image_dir.iterdir()):
        return
    from huggingface_hub import hf_hub_download

    archive = hf_hub_download(
        "TsinghuaC3I/MedXpertQA",
        "images.zip",
        repo_type="dataset",
        revision=os.environ.get("MEDXPERTQA_REVISION"),
    )
    image_dir.mkdir(exist_ok=True)
    with zipfile.ZipFile(archive) as zf:
        for name in zf.namelist():
            if not name.endswith("/"):
                (image_dir / Path(name).name).write_bytes(zf.read(name))


def install_param_shim(llm_agent) -> None:
    drop = [p.strip() for p in os.environ.get("MEDXPERTQA_PARITY_DROP_PARAMS", "").split(",") if p.strip()]
    token_param = os.environ.get("MEDXPERTQA_PARITY_TOKEN_PARAM") or None
    if not drop and not token_param:
        return
    completions = llm_agent.client.chat.completions
    original_create = completions.create

    def create(**kwargs):
        if token_param:
            for name in ("max_tokens", "max_completion_tokens"):
                if name in kwargs and name != token_param:
                    kwargs[token_param] = kwargs.pop(name)
        for name in drop:
            kwargs.pop(name, None)
        return original_create(**kwargs)

    completions.create = create


def failed(output: dict) -> bool:
    return NO_ANSWER in (output.get("prediction_rationale"), output.get("response"))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--ids-file", type=Path, default=HERE / "parity_ids.txt")
    parser.add_argument("--num-threads", type=int, default=8)
    parser.add_argument("--temperature", type=float, default=0)
    parser.add_argument("--max-retries", type=int, default=2)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    ids_path = args.ids_file.resolve()
    os.chdir(EVAL_DIR)  # upstream uses paths relative to eval/
    sys.path.insert(0, str(EVAL_DIR))
    os.environ["MEDXPERTQA_PARITY_MODEL"] = args.model
    ensure_images()

    import main as upstream  # noqa: E402  (upstream eval/main.py)
    from config import PromptTemplates
    from model import APIAgent

    ids = [line.strip() for line in ids_path.read_text().splitlines() if line.strip()]
    if args.limit:
        ids = ids[: args.limit]
    with open("data/medxpertqa/input/medxpertqa_mm_input.jsonl", encoding="utf-8") as f:
        by_id = {s["id"]: s for s in map(json.loads, filter(str.strip, f))}
    missing = [i for i in ids if i not in by_id]
    if missing:
        raise SystemExit(f"ids not in the upstream MM input file: {missing[:5]}")

    llm_agent = APIAgent(args.model)
    llm_agent.temperature = args.temperature
    if os.environ.get("MEDXPERTQA_PARITY_MAX_TOKENS"):
        llm_agent.max_tokens = int(os.environ["MEDXPERTQA_PARITY_MAX_TOKENS"])
    install_param_shim(llm_agent)
    prompt_templates = PromptTemplates().load_templates("medxpertqa", args.model)
    run_args = argparse.Namespace(
        model=args.model, dataset="medxpertqa", method="zero_shot", prompting_type="cot"
    )

    def run_one(position_and_id):
        position, sample_id = position_and_id
        sample = copy.deepcopy(by_id[sample_id])
        output, _, _ = upstream.complete_item(
            run_args, "mm", llm_agent, prompt_templates, sample, [], position + 1
        )
        output.pop("confidence", None)  # token log-probabilities; large and unused here
        return sample_id, output

    outputs: dict[str, dict] = {}
    pending = list(enumerate(ids))
    for attempt in range(args.max_retries + 1):
        if not pending:
            break
        with ThreadPoolExecutor(max_workers=max(1, args.num_threads)) as pool:
            for sample_id, output in pool.map(run_one, pending):
                outputs[sample_id] = output
        pending = [(p, i) for p, i in pending if failed(outputs[i])]
        if pending:
            print(f"attempt {attempt + 1}: {len(pending)} question(s) without an answer")

    out_dir = Path("outputs") / "harbor_parity" / args.model.replace("/", "_") / args.run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "medxpertqa_mm_output.jsonl", "w", encoding="utf-8") as f:
        for sample_id in ids:
            f.write(json.dumps(outputs[sample_id], ensure_ascii=False) + "\n")

    correct = sum(bool(outputs[i]["correct"]) for i in ids)
    result = {
        "model": args.model,
        "run_name": args.run_name,
        "n_questions": len(ids),
        "n_correct": correct,
        "accuracy_percent": round(100 * correct / len(ids), 4),
        "n_without_answer": sum(failed(outputs[i]) for i in ids),
        "temperature": args.temperature,
        "drop_params": os.environ.get("MEDXPERTQA_PARITY_DROP_PARAMS", ""),
        "token_param": os.environ.get("MEDXPERTQA_PARITY_TOKEN_PARAM", ""),
        "max_tokens": llm_agent.max_tokens,
        "per_question": {i: bool(outputs[i]["correct"]) for i in ids},
    }
    (out_dir / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "per_question"}, indent=2))
    print(f"written to {EVAL_DIR / out_dir}")


if __name__ == "__main__":
    main()
