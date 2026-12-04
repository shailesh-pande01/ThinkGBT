"""Local Flask web server for ThinkGBT bit-level streaming chat."""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
from pathlib import Path
from typing import Any

# Allow running directly as `python web/app.py` as well as `python -m web.app`
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from flask import Flask, Response, jsonify, render_template, request, stream_with_context

from thinkgbt.binary.encoder import bits_to_string, text_to_bits, text_to_bytes
from thinkgbt.inference.generator import BitGenerator


def _format_sse(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def _resolve_default_checkpoint() -> Path:
    pt_path = _ROOT / "checkpoints" / "current.pt"
    npz_path = _ROOT / "web" / "weights" / "thinkgbt_default.npz"
    if pt_path.exists():
        try:
            import torch  # noqa: F401
            return pt_path
        except ImportError:
            pass
    if npz_path.exists():
        return npz_path
    return pt_path


def create_app(
    checkpoint_path: str | Path | None = None,
    num_threads: int = 0,
) -> Flask:
    """Create and configure the ThinkGBT Flask application."""
    app = Flask(
        __name__,
        template_folder=str(Path(__file__).parent / "templates"),
        static_folder=str(Path(__file__).parent / "static"),
    )

    resolved_ckpt = (
        _resolve_default_checkpoint()
        if checkpoint_path is None
        else Path(checkpoint_path)
    )
    generator = BitGenerator(
        checkpoint=resolved_ckpt,
        num_threads=num_threads,
        allow_missing=True,
    )
    gen_lock = threading.Lock()

    app.config["BIT_GENERATOR"] = generator
    app.config["GEN_LOCK"] = gen_lock

    @app.get("/")
    def index() -> str:
        return render_template("index.html")

    @app.get("/api/status")
    def api_status() -> Response:
        gen: BitGenerator = app.config["BIT_GENERATOR"]
        return jsonify(gen.status)

    @app.post("/api/encode")
    def api_encode() -> tuple[Response, int] | Response:
        body = request.get_json(silent=True)
        if not isinstance(body, dict) or not isinstance(body.get("text"), str):
            return jsonify({"error": "Request JSON must include string field 'text'."}), 400
        text = body["text"]
        raw = text_to_bytes(text)
        bits = text_to_bits(text)
        return jsonify(
            {
                "utf8_bytes": list(raw),
                "hex": " ".join(f"{b:02X}" for b in raw),
                "bits": bits_to_string(bits, group=8),
                "n_bits": len(bits),
            }
        )

    @app.post("/api/generate")
    def api_generate() -> tuple[Response, int] | Response:
        gen: BitGenerator = app.config["BIT_GENERATOR"]
        lock: threading.Lock = app.config["GEN_LOCK"]

        if not gen.is_loaded:
            return (
                jsonify(
                    {
                        "error": (
                            "No trained model found at checkpoints/current.pt. "
                            "Please run .\\train.ps1 first."
                        )
                    }
                ),
                503,
            )

        body = request.get_json(silent=True)
        if not isinstance(body, dict):
            return jsonify({"error": "Invalid JSON body."}), 400

        prompt = body.get("prompt")
        if not isinstance(prompt, str) or not prompt.strip():
            return jsonify({"error": "Prompt must be a non-empty string."}), 400
        if len(prompt) > 500:
            return jsonify({"error": "Prompt must be 500 characters or fewer."}), 400

        mode = body.get("mode", "greedy")
        if mode not in ("greedy", "temperature"):
            return jsonify({"error": "mode must be 'greedy' or 'temperature'."}), 400

        try:
            temperature = float(body.get("temperature", 1.0))
        except (TypeError, ValueError):
            return jsonify({"error": "temperature must be a number."}), 400
        if mode == "temperature" and not (0.1 <= temperature <= 1.5):
            return jsonify({"error": "temperature must be between 0.1 and 1.5."}), 400

        try:
            max_new_bytes = int(body.get("max_new_bytes", 100))
        except (TypeError, ValueError):
            return jsonify({"error": "max_new_bytes must be an integer."}), 400
        if not (1 <= max_new_bytes <= 200):
            return jsonify({"error": "max_new_bytes must be between 1 and 200."}), 400

        if not lock.acquire(blocking=False):
            return jsonify({"error": "ThinkGBT is already generating"}), 429

        def event_stream():
            try:
                for ev in gen.generate_stream(
                    prompt,
                    mode=mode,
                    temperature=temperature,
                    max_new_bytes=max_new_bytes,
                ):
                    yield _format_sse(ev["event"], ev["data"])
            except Exception as exc:
                yield _format_sse("error", {"message": str(exc)})
            finally:
                lock.release()

        headers = {
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        }
        return Response(
            stream_with_context(event_stream()),
            mimetype="text/event-stream",
            headers=headers,
        )

    return app


app = create_app()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run ThinkGBT local web server")
    parser.add_argument("--port", type=int, default=5000)
    parser.add_argument("--checkpoint", default="checkpoints/current.pt")
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--pid-file", default="reports/web.pid")
    args = parser.parse_args()

    pid_path = Path(args.pid_file)
    pid_path.parent.mkdir(parents=True, exist_ok=True)
    pid_path.write_text(str(os.getpid()), encoding="utf-8")

    server_app = create_app(checkpoint_path=args.checkpoint, num_threads=args.threads)
    try:
        server_app.run(host="127.0.0.1", port=args.port, threaded=True, debug=False)
    finally:
        if pid_path.exists():
            try:
                if pid_path.read_text(encoding="utf-8").strip() == str(os.getpid()):
                    pid_path.unlink()
            except OSError:
                pass


if __name__ == "__main__":
    main()
