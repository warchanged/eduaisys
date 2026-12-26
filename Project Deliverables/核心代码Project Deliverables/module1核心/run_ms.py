# -*- coding: utf-8 -*-
"""
run_ms.py (final, stable for Qwen-7B-Chat)

Fixes:
1) Uses tokenizer.apply_chat_template() when available (Chat model friendly).
2) Decodes ONLY generated tokens (excludes prompt tokens).
3) Extracts the first JSON object from model output (supports ```json fences + fullwidth braces).
4) Validates minimal MCQ schema; writes valid items to questions.jsonl.
5) Writes raw outputs to raw_generations.log and failures to failed_cases.jsonl.
6) Optional retries to reduce occasional format drift.

Usage example:
python run_ms.py \
  --model_dir /root/autodl-tmp/models/qwen/Qwen-7B-Chat \
  --points knowledge_points_example.txt \
  --per_point 3 \\
  --out_dir output/structured_v3 \\
  --prompt_module structured_prompt \\
  --temperature 0.2 --top_p 0.9 --retries 2
"""

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any, Dict, Optional

import torch
from modelscope import AutoModelForCausalLM, AutoTokenizer

REQ_OPTIONS = ["A", "B", "C", "D"]


def ensure_dir(p: str):
    Path(p).mkdir(parents=True, exist_ok=True)


def load_points(path: str):
    pts = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            pts.append(s)
    return pts


def extract_first_json_object(text: str):
    """Extract the first balanced JSON object from raw text."""
    if not text:
        return None

    t = text.strip().replace("｛", "{").replace("｝", "}")

    # 如果有代码块，优先取代码块内部
    if "```" in t:
        parts = t.split("```")
        for part in parts:
            part = part.strip()
            if not part:
                continue
            if part.startswith("json"):
                part = part[4:].strip()
            candidate = extract_first_json_object(part)
            if candidate:
                return candidate

    start = t.find("{")
    if start == -1:
        return None

    depth = 0
    in_string = False
    escape = False

    for i in range(start, len(t)):
        ch = t[i]

        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
        else:
            if ch == '"':
                in_string = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return t[start:i+1]

    return None


def validate_question_obj(obj: Dict[str, Any]) -> Optional[str]:
    """Return None if ok else reason string."""
    if not isinstance(obj, dict):
        return "not a dict"

    if not str(obj.get("knowledge_point", "")).strip():
        return "missing knowledge_point"

    q = str(obj.get("question", "")).strip()
    if not q:
        return "missing question"
    # light check: encourage question mark
    # (do not hard-fail if absent, but you can uncomment to enforce)
    # if not q.endswith("？") and not q.endswith("?"):
    #     return "question not ending with ?"

    options = obj.get("options", None)
    if not isinstance(options, dict):
        return "options not a dict"

    for k in REQ_OPTIONS:
        if k not in options:
            return f"missing option {k}"
        if not str(options.get(k, "")).strip():
            return f"empty option {k}"

    ans = str(obj.get("answer", "")).strip().upper()
    if ans not in REQ_OPTIONS:
        return "invalid answer"

    return None


def build_input(tok, prompt: str, device):
    """Build model inputs; use chat template if available, otherwise manually format for old Qwen-Chat."""
    chat_template = getattr(tok, "chat_template", None)

    if hasattr(tok, "apply_chat_template") and chat_template:
        messages = [{"role": "user", "content": prompt}]
        input_ids = tok.apply_chat_template(
            messages,
            add_generation_prompt=True,
            return_tensors="pt"
        ).to(device)
        return {
            "input_ids": input_ids,
            "_prompt_len": input_ids.shape[-1],
            "_mode": "chat_template"
        }
    else:
        # fallback for old Qwen-7B-Chat: manually build chat-style prompt
        qwen_chat_prompt = (
            "<|im_start|>system\n"
            "你是一个严谨的中文历史命题助手。\n"
            "<|im_end|>\n"
            "<|im_start|>user\n"
            f"{prompt}\n"
            "<|im_end|>\n"
            "<|im_start|>assistant\n"
        )
        enc = tok(qwen_chat_prompt, return_tensors="pt", add_special_tokens=False)
        enc = {k: v.to(device) for k, v in enc.items()}
        enc["_prompt_len"] = enc["input_ids"].shape[-1]
        enc["_mode"] = "manual_qwen_chat"
        return enc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_dir", required=True)
    ap.add_argument("--lora_dir", default="", help="LoRA adapter dir (e.g., lora_ckpt/qwen7b_lora_bf16_v1)")
    ap.add_argument("--points", required=True)
    ap.add_argument("--per_point", type=int, default=2)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--prompt_module", required=True)  # e.g., structured_prompt
    ap.add_argument("--max_new_tokens", type=int, default=512)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top_p", type=float, default=0.9)
    ap.add_argument("--repetition_penalty", type=float, default=1.0)
    ap.add_argument("--no_repeat_ngram_size", type=int, default=0)
    ap.add_argument("--retries", type=int, default=2, help="retries when no-json/json-parse/validation fails")  # NEW
    args = ap.parse_args()

    ensure_dir(args.out_dir)
    raw_log = os.path.join(args.out_dir, "raw_generations.log")
    out_jsonl = os.path.join(args.out_dir, "questions.jsonl")
    failed_jsonl = os.path.join(args.out_dir, "failed_cases.jsonl")

    # Import prompt module
    pm = __import__(args.prompt_module)
    if not hasattr(pm, "build_prompt"):
        raise RuntimeError(f"{args.prompt_module}.py 必须提供 build_prompt(knowledge_point, idx=0) 函数")
    build_prompt = pm.build_prompt
    print("PROMPT_MODULE_FILE =", getattr(pm, "__file__", "<unknown>"))

    print("Loading tokenizer/model via ModelScope...")
    tok = AutoTokenizer.from_pretrained(args.model_dir, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_dir,
        trust_remote_code=True,
        device_map="auto",
        torch_dtype=torch.float16
    ).eval()

    # Optional: load LoRA adapter
    if args.lora_dir:
        try:
            from peft import PeftModel
        except Exception as e:
            raise RuntimeError(
                "peft 未安装或不可用。请先在当前环境中安装：pip install -U peft\n原始错误：" + str(e)
            )
        model = PeftModel.from_pretrained(model, args.lora_dir)
        model = model.eval()
        print(f"[LoRA] loaded adapter: {args.lora_dir}")

    points = load_points(args.points)
    total = len(points) * args.per_point
    print(f"Loaded {len(points)} points, generating {total} questions...")

    gen_kwargs = dict(
        max_new_tokens=args.max_new_tokens,
        do_sample=True,
        temperature=args.temperature,
        top_p=args.top_p,
        eos_token_id=tok.eos_token_id,
        pad_token_id=tok.eos_token_id,  # IMPORTANT for stability
    )
    if args.repetition_penalty and args.repetition_penalty != 1.0:
        gen_kwargs["repetition_penalty"] = args.repetition_penalty
    if args.no_repeat_ngram_size and args.no_repeat_ngram_size > 0:
        gen_kwargs["no_repeat_ngram_size"] = args.no_repeat_ngram_size

    n = 0
    ok_n = 0
    fail_n = 0

    with open(raw_log, "a", encoding="utf-8") as flog, \
         open(out_jsonl, "a", encoding="utf-8") as fout, \
         open(failed_jsonl, "a", encoding="utf-8") as ffail:

        for kp in points:
            for i in range(args.per_point):
                # Build prompt (idx-aware preferred)
                try:
                    prompt = build_prompt(kp, idx=i)
                except TypeError:
                    prompt = build_prompt(kp)

                # Retry loop
                success = False
                last_reason = None
                last_text = ""
                last_j = None
                last_obj = None

                for attempt in range(args.retries + 1):
                    enc = build_input(tok, prompt, model.device)

                    with torch.no_grad():
                        out = model.generate(input_ids=enc["input_ids"], **gen_kwargs)

                    # Decode only generated part
                    gen_ids = out[0][enc["_prompt_len"]:]
                    text = tok.decode(gen_ids, skip_special_tokens=True).strip()

                    last_text = text

                    # log raw each attempt (keep short header)
                    flog.write(f"\n===== {args.prompt_module} | {kp} | idx={i} | attempt={attempt} | mode={enc['_mode']} =====\n")
                    flog.write(text + "\n")

                    j = extract_first_json_object(text)
                    last_j = j
                    if j is None:
                        last_reason = "no JSON object found"
                        continue

                    try:
                        obj = json.loads(j)
                        last_obj = obj
                    except Exception as e:
                        last_reason = f"json loads error: {e}"
                        continue

                    err = validate_question_obj(obj)
                    if err is not None:
                        last_reason = err
                        continue

                    # success
                    fout.write(json.dumps(obj, ensure_ascii=False) + "\n")
                    ok_n += 1
                    success = True
                    break

                if not success:
                    fail_n += 1
                    ffail.write(json.dumps({
                        "knowledge_point": kp,
                        "idx_in_point": i,
                        "prompt_module": args.prompt_module,
                        "prompt": prompt,
                        "raw_text": last_text,
                        "json_text": last_j,
                        "json_obj": last_obj,
                        "reason": last_reason or "unknown",
                        "ts": time.time()
                    }, ensure_ascii=False) + "\n")

                n += 1
                print(f"[{n}/{total}] {'ok' if success else 'fail(' + (last_reason or 'unknown') + ')'}", flush=True)

    print("Done.")
    print("Outputs:")
    print(" -", out_jsonl)
    print(" -", raw_log)
    print(" -", failed_jsonl)
    print(f"Stats: ok={ok_n}, failed={fail_n}, total={total}")


if __name__ == "__main__":
    main()
