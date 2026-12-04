"""Interactive terminal chat CLI for ThinkGBT."""

from __future__ import annotations

import argparse

from thinkgbt.inference.generator import BitGenerator


def main() -> None:
    parser = argparse.ArgumentParser(description="ThinkGBT interactive binary terminal chat")
    parser.add_argument("--checkpoint", default="checkpoints/current.pt")
    parser.add_argument("--mode", choices=["greedy", "temperature"], default="greedy")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--max-new-bytes", type=int, default=100)
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--show-bits", action="store_true", help="Display input and output bit streams")
    args = parser.parse_args()

    gen = BitGenerator(checkpoint=args.checkpoint, num_threads=args.threads)
    st = gen.status
    print(
        f"ThinkGBT v0.1 ready | params={st['params']:,} | step={st['step']} | "
        f"threads={st['threads']}"
    )
    print("Type a message and press Enter (Ctrl+C or 'exit' to quit).\n")

    while True:
        try:
            prompt = input("You> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye.")
            break
        if not prompt:
            continue
        if prompt.lower() in {"exit", "quit"}:
            break

        print("GBT> ", end="", flush=True)
        meta_data = None
        done_data = None
        printed = ""
        for ev in gen.generate_stream(
            prompt,
            mode=args.mode,
            temperature=args.temperature,
            max_new_bytes=args.max_new_bytes,
        ):
            if ev["event"] == "meta":
                meta_data = ev["data"]
            elif ev["event"] == "byte":
                delta = ev["data"]["text_delta"]
                if delta:
                    print(delta, end="", flush=True)
                    printed += delta
            elif ev["event"] == "done":
                done_data = ev["data"]

        if done_data and len(done_data["response"]) > len(printed):
            print(done_data["response"][len(printed) :], end="", flush=True)
        print()

        if args.show_bits and meta_data and done_data:
            print(f"  [in  {meta_data['n_input_bits']} bits] {meta_data['prompt_bits']}")
            print(f"  [out {done_data['n_generated_bits']} bits] {done_data['generated_bits']}")
            print(
                f"  [stats] utf8_valid={done_data['utf8_valid']} "
                f"stopped_by={done_data['stopped_by']} "
                f"{done_data['duration_ms']:.1f}ms ({done_data['bits_per_second']:.1f} bits/s)"
            )
        print()


if __name__ == "__main__":
    main()
