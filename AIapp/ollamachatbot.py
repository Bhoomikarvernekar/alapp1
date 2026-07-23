import argparse
import json
import os
import sys
import urllib.error
import urllib.request
from typing import Optional

from env_config import load_env

load_env()


DEFAULT_MODEL = os.environ.get("OLLAMA_MODEL", "llama3.2")
DEFAULT_HOST = os.environ.get("OLLAMA_HOST") or "http://127.0.0.1:11434"


def build_payload(prompt: str, model: str, stream: bool = False) -> dict:
    return {
        "model": model,
        "prompt": prompt,
        "stream": stream,
        "options": {"temperature": 0.7},
    }


def extract_response_text(raw_response: str) -> str:
    fragments = []
    for line in raw_response.splitlines():
        if not line.strip():
            continue
        try:
            payload = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(payload, dict) and "response" in payload:
            fragments.append(payload["response"])
    return "".join(fragments).strip()


def check_ollama_connection(host: str) -> None:
    request = urllib.request.Request(f"{host}/api/tags")
    with urllib.request.urlopen(request, timeout=10) as response:
        if response.status != 200:
            raise RuntimeError(f"Ollama returned status {response.status}")


def generate_response(prompt: str, model: str, host: str) -> str:
    payload = json.dumps(build_payload(prompt, model, stream=False)).encode("utf-8")
    request = urllib.request.Request(
        f"{host}/api/generate",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        raw_response = response.read().decode("utf-8")
    return extract_response_text(raw_response)


def chat_loop(model: str, host: str) -> None:
    print("Simple Ollama Chatbot")
    print("Type 'exit' or 'quit' to leave.\n")

    while True:
        try:
            user_input = input("You: ").strip()
        except KeyboardInterrupt:
            print("\nGoodbye!")
            break

        if user_input.lower() in {"exit", "quit", "bye"}:
            print("Goodbye!")
            break

        if not user_input:
            continue

        print("Bot: ", end="", flush=True)
        try:
            reply = generate_response(user_input, model, host)
        except urllib.error.URLError as exc:
            print(f"Connection error: {exc}")
            print("Make sure Ollama is running locally and the model is installed.")
            break
        except Exception as exc:  # pragma: no cover - defensive path
            print(f"Unexpected error: {exc}")
            break

        if reply:
            print(reply)
        else:
            print("<no response>")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Simple AI chat app powered by Ollama")
    parser.add_argument("--model", default=DEFAULT_MODEL, help=f"Ollama model to use (default: {DEFAULT_MODEL})")
    parser.add_argument("--host", default=DEFAULT_HOST, help=f"Ollama host URL (default: {DEFAULT_HOST})")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    print(f"Connecting to Ollama at {args.host}...")

    try:
        check_ollama_connection(args.host)
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, RuntimeError) as exc:
        print(f"Could not reach Ollama: {exc}")
        print("Please install Ollama, start it, and pull a model such as 'llama3.2'.")
        print("If you want, I can help you install it next.")
        return 1

    print(f"Using model: {args.model}")
    chat_loop(args.model, args.host)
    return 0


if __name__ == "__main__":
    sys.exit(main())
  