"""
Streaming one-shot generation.

    python3 scripts/run.py --prompt "def fibonacci(n):"
    echo "Write a haiku about GPUs" | python3 scripts/run.py

Tokens print live as they are committed by the spec-decode loop.
Auto-applies the Qwen3.5/3.6 chat template unless --raw is passed.

Default target is Qwen3.6-27B-Q4_K_M.gguf. Override with `--target` or the
`LUCE_TARGET` env var.
The HF tokenizer repo defaults to `Qwen/Qwen3.6-27B` and can be overridden via
the `LUCE_TOKENIZER` env var.
"""
import argparse
import os
import re
import struct
import subprocess
import sys
import tempfile
from pathlib import Path


def default_paths():
    return {
        "target": os.environ.get("LUCE_TARGET",
                                 "models/Qwen3.6-27B-Q4_K_M.gguf"),
        "draft":  os.environ.get("LUCE_DRAFT", "models/draft"),
        "bin":    "build/test_dflash" + (".exe" if sys.platform == "win32" else ""),
    }


def _target_version(target_path: str | None) -> str | None:
    """Extract the model version token (e.g. '3.6') from a target filename."""
    if not target_path:
        return None
    m = re.search(r"[Qq]wen(\d+\.\d+)", os.path.basename(target_path))
    return m.group(1) if m else None


def resolve_draft(draft_dir: str, target_path: str | None = None) -> str:
    if draft_dir.endswith(".safetensors"):
        p = Path(draft_dir)
        if p.is_file():
            return str(p)
        raise FileNotFoundError(f"draft safetensors not found: {draft_dir}")

    p = Path(draft_dir)
    if p.is_file():
        return str(p)
    if p.is_dir():
        for pattern in ("dflash-draft-*.gguf", "*.gguf", "model.safetensors"):
            matches = sorted(p.rglob(pattern))
            if not matches:
                continue
            if len(matches) > 1:
                # Multiple drafts present (e.g. 3.5 and 3.6). sorted()[0] would
                # pick alphabetically (3.5 before 3.6), which can mismatch the
                # target. Prefer the draft whose version token matches target.
                ver = _target_version(target_path)
                if ver:
                    preferred = [m for m in matches
                                 if f"-{ver}-" in m.name or f"-{ver}." in m.name]
                    if preferred:
                        matches = preferred
                if len(matches) > 1:
                    sys.stderr.write(
                        f"[run.py] {len(matches)} draft files under {draft_dir}; "
                        f"using {matches[0].name}. Pass --draft or set "
                        f"LUCE_DRAFT to select explicitly.\n")
            return str(matches[0])

    raise FileNotFoundError(
        f"no DFlash draft GGUF or model.safetensors under {draft_dir}. Download it as documented in the README, or pass --draft explicitly."
    )


def tokenize(tokenizer, text: str, out_path: str) -> int:
    ids = tokenizer.encode(text, add_special_tokens=False)
    with open(out_path, "wb") as f:
        for t in ids:
            f.write(struct.pack("<i", int(t)))
    return len(ids)


def main():
    d = default_paths()
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt", type=str, default=None)
    ap.add_argument("--n-gen", type=int, default=256)
    ap.add_argument("--target", type=str, default=d["target"])
    ap.add_argument("--draft",  type=str, default=d["draft"])
    ap.add_argument("--bin",    type=str, default=d["bin"])
    ap.add_argument("--budget", type=int, default=22)
    ap.add_argument("--raw", action="store_true")
    ap.add_argument("--system", type=str, default=None)
    ap.add_argument("--kv-q4", action="store_true",
                    help="Q4_0 KV cache (required for max_ctx=131072)")
    ap.add_argument("--kv-tq3", action="store_true",
                    help="TQ3_0 KV cache (3.5 bpv, near-lossless)")
    ap.add_argument("--kv-f16", action="store_true",
                    help="F16 KV cache (unquantized)")
    ap.add_argument("--cache-type-k", "--ctk", dest="cache_type_k", default=None,
                    choices=["f16","bf16","q4_0","q4_1","q5_0","q5_1","q8_0","tq3_0"],
                    help="K cache element type (overrides --kv-q4/--kv-tq3/--kv-f16 for K). "
                         "See kv_quant.cpp for supported (K,V) pairs.")
    ap.add_argument("--cache-type-v", "--ctv", dest="cache_type_v", default=None,
                    choices=["f16","bf16","q4_0","q4_1","q5_0","q5_1","q8_0","tq3_0"],
                    help="V cache element type (overrides --kv-q4/--kv-tq3/--kv-f16 for V).")
    ap.add_argument("--fa-window", type=int, default=None,
                    help="Sliding window for FA layers (KV positions). 0 = full "
                         "attention. Default 2048 (set in C++); only kicks in "
                         "once kv_cache > window.")
    ap.add_argument("--draft-swa", type=int, default=None,
                    help="Draft SWA window (Qwen3.6 pattern: layers 0..n-2 use "
                         "sliding window). 0 = disabled. Typical value: 2048.")
    ap.add_argument("--draft-ctx-max", type=int, default=None,
                    help="Draft context cap (default 2048). Raise to let the "
                         "full-attention layer see more context. Requires "
                         "--draft-swa < this value to activate SWA truncation.")
    ap.add_argument("--max-ctx", type=int, default=0,
                    help="Override max KV context (default: auto-fit "
                         "prompt+n_gen+block, aligned to 256). Passing a "
                         "value much larger than needed (e.g. 131072 on a "
                         "16K prompt) massively degrades attention speed "
                         "because the kernel strides over unused KV.")
    args = ap.parse_args()

    prompt_text = args.prompt if args.prompt else sys.stdin.read().strip()
    if not prompt_text:
        sys.exit("no prompt")

    from transformers import AutoTokenizer
    tok_repo = os.environ.get("LUCE_TOKENIZER", "Qwen/Qwen3.6-27B")
    tokenizer = AutoTokenizer.from_pretrained(tok_repo,
                                              trust_remote_code=True)

    if args.raw:
        text = prompt_text
    else:
        msgs = []
        if args.system:
            msgs.append({"role": "system", "content": args.system})
        msgs.append({"role": "user", "content": prompt_text})
        text = tokenizer.apply_chat_template(msgs, tokenize=False,
                                             add_generation_prompt=True)

    draft_path = resolve_draft(args.draft, args.target)
    im_end_id = tokenizer.encode("<|im_end|>", add_special_tokens=False)
    im_end_id = im_end_id[0] if im_end_id else -1

    args.bin = str(Path(args.bin).resolve())
    bin_dir = str(Path(args.bin).parent)
    dll_dir = str(Path(args.bin).parent / "bin")
    env = {**os.environ}
    if sys.platform == "win32":
        env["PATH"] = dll_dir + os.pathsep + bin_dir + os.pathsep + env.get("PATH", "")
    if args.cache_type_k:
        env["LUCE_KV_K"] = args.cache_type_k
    if args.cache_type_v:
        env["LUCE_KV_V"] = args.cache_type_v
    if args.kv_q4:
        env["LUCE_KV_Q4"] = "1"
    if args.kv_tq3:
        env["LUCE_KV_TQ3"] = "1"
    if args.kv_f16:
        env["LUCE_KV_F16"] = "1"
    if args.fa_window is not None:
        env["LUCE_FA_WINDOW"] = str(args.fa_window)
    if args.draft_swa is not None:
        env["LUCE_DRAFT_SWA"] = str(args.draft_swa)
    if args.draft_ctx_max is not None:
        env["LUCE_DRAFT_CTX_MAX"] = str(args.draft_ctx_max)

    with tempfile.TemporaryDirectory() as tmp:
        in_bin  = os.path.join(tmp, "prompt.bin")
        out_bin = os.path.join(tmp, "out.bin")
        n_tok = tokenize(tokenizer, text, in_bin)
        # Auto-fit max_ctx: prompt + gen + a small verify pad, aligned to
        # FATTN_KQ_STRIDE=256. Oversizing this is a performance trap —
        # attention compute scales with the allocated max_ctx, not the
        # actual filled kv_len, so a 131072 max_ctx on a 16K prompt runs
        # attention 8× slower than necessary (verified: 32K prompt with
        # max_ctx=131072 + --kv-q4 → 1035s prefill vs 38s at max_ctx=32768).
        if args.max_ctx > 0:
            max_ctx = args.max_ctx
        else:
            pad = 64  # covers q_len=16 + ddtree budget up to 22 with margin
            max_ctx = ((n_tok + args.n_gen + pad + 255) // 256) * 256
        print(f"[run] prompt {n_tok} tokens, streaming up to {args.n_gen} tokens, max_ctx={max_ctx}",
              file=sys.stderr, flush=True)

        r, w = os.pipe()
        if sys.platform == "win32":
            import msvcrt
            os.set_inheritable(w, True)
            stream_fd_val = int(msvcrt.get_osfhandle(w))
        else:
            stream_fd_val = w
        cmd = [args.bin, args.target, draft_path, in_bin,
               str(args.n_gen), out_bin,
               "--fast-rollback", "--ddtree", f"--ddtree-budget={args.budget}",
               f"--max-ctx={max_ctx}",
               f"--stream-fd={stream_fd_val}"]
        # Forward diagnostics as they arrive. Piping stderr without draining it
        # can block the decoder before it writes anything to the token pipe.
        if sys.platform == "win32":
            proc = subprocess.Popen(cmd, env=env, close_fds=False,
                                    stdout=sys.stderr)
        else:
            proc = subprocess.Popen(cmd, pass_fds=(w,), env=env,
                                    stdout=sys.stderr)
        os.close(w)

        generated = 0
        try:
            while True:
                b = os.read(r, 4)
                if not b or len(b) < 4:
                    break
                tok_id = struct.unpack("<i", b)[0]
                generated += 1
                if tok_id == im_end_id:
                    break
                sys.stdout.write(tokenizer.decode([tok_id]))
                sys.stdout.flush()
        except KeyboardInterrupt:
            proc.terminate()
            sys.stderr.write("\n[run] interrupted\n")
            return
        finally:
            proc.wait()
            os.close(r)
        if proc.returncode:
            code = proc.returncode
            sys.exit(code if code > 0 else 128 - code)
        print(file=sys.stderr, flush=True)
        print(f"[run] generated {generated} tokens", file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
