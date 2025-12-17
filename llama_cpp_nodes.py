# comfyui_llamacpp_nodes.py
# Two-node architecture using llama-cpp-python server (python -m llama_cpp.server)
# Node 1: Starts / ensures llama_cpp.server is running
# Node 2: Sends prompts to OpenAI-compatible endpoints

import os
import re
import sys
import time
import socket
import subprocess
import threading
import requests
import atexit
from dataclasses import dataclass
from typing import Optional

# -----------------------------------------------------------------------------
# Global server state
# -----------------------------------------------------------------------------

LLM_PROCESS = None
LLM_LOCK = threading.Lock()
LLM_SEED = None
LAST_PROMPT = ""
LAST_ANSWER = ""


# -----------------------------------------------------------------------------
# Utilities
# -----------------------------------------------------------------------------


@dataclass
class LLMCache:
    prompt: Optional[str] = None
    seed: Optional[int] = None
    answer: Optional[str] = None


def is_port_open(host, port):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.5)
        return s.connect_ex((host, port)) == 0


def wait_for_server(host, port, timeout=10.0):
    start = time.time()
    while time.time() - start < timeout:
        if is_port_open(host, port):
            return True
        time.sleep(1)
    return False


def _wait_for_llm(host: str, port: str):
    """Blocks until the LLM port is accepting requests."""
    print("Waiting for LLM to load...")
    while True:
        try:
            requests.get(f"http://{host}:{port}/v1/models")
            print("LLM Engine is Ready!")
            break
        except requests.exceptions.ConnectionError:
            time.sleep(1)


def _format_response(text):
    think_match = re.search(
        r"<\|channel\|>analysis<\|message\|>(.*?)<\|end\|>", text, re.DOTALL
    )
    msg_match = re.search(r"<\|channel\|>final<\|message\|>(.*)", text, re.DOTALL)
    if think_match or msg_match:
        thinking = think_match.group(1).strip() if think_match else None
        message = msg_match.group(1).strip() if msg_match else None
        return {"thinking": thinking, "message": message}
    bold_match = re.search(r"\*\*(.*?)\*\*", text)
    if bold_match:
        # Extract only the inner part (e.g., "Donald J. Trump")
        return {"thinking": None, "message": bold_match.group(1).strip()}
    # --- CASE 3: Fallback (Plain Text) ---
    # If no tags and no bold text, just return the raw text
    return {"thinking": None, "message": text}


def _send_payload(server_url: str, payload: dict) -> str:
    try:
        r = requests.post(
            f"{server_url}/v1/chat/completions",
            json=payload,
            timeout=120,
        )
        r.raise_for_status()
        data = r.json()
        print(data)
        text = data["choices"][0]["message"]["content"]
        text = _format_response(text)
        return text
    except Exception as e:
        text = f"[llama.cpp error] {e}"


@atexit.register
def cleanup():
    global LLM_PROCESS
    if LLM_PROCESS and LLM_PROCESS.poll() is None:
        LLM_PROCESS.terminate()


# -----------------------------------------------------------------------------
# Node 1: Llama.cpp (Python) Server
# -----------------------------------------------------------------------------


class LlamaCppPythonServerNode:
    """
    Starts (or reuses) llama-cpp-python's HTTP server:
    python -m llama_cpp.server

    Outputs a server URL for downstream nodes.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model_path": (
                    "STRING",
                    {"default": "models/llama/model.gguf"},
                ),
                "host": (
                    "STRING",
                    {"default": "127.0.0.1"},
                ),
                "port": (
                    "INT",
                    {"default": 8000, "min": 1, "max": 65535},
                ),
                "n_gpu_layers": (
                    "INT",
                    {"default": -1, "min": -5, "max": 999},
                ),
                "auto_start": (
                    ["on", "off"],
                    {"default": "on"},
                ),
                "time_out": ("FLOAT", {"default": 120, "min": 0, "max": 999}),
            }
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("server_url",)

    FUNCTION = "run"
    CATEGORY = "LLM / llama.cpp"

    def run(self, model_path, host, port, n_gpu_layers, auto_start, time_out):
        global LLM_PROCESS

        server_url = f"http://{host}:{port}"

        if auto_start == "off":
            return (server_url,)

        with LLM_LOCK:

            if LLM_PROCESS and LLM_PROCESS.poll() is None:
                return (server_url,)
            port_status = is_port_open(host, port)
            print(f"PORT: {port_status}")
            cmd = [
                sys.executable,
                "-m",
                "llama_cpp.server",
                "--model",
                model_path,
                "--host",
                host,
                "--port",
                str(port),
                "--n_gpu_layers",
                str(n_gpu_layers),
            ]
            print(f"Running Server")
            print(f"CMD: {cmd}")
            LLM_PROCESS = subprocess.Popen(
                cmd,
                # stdout=subprocess.DEVNULL,
                # stderr=subprocess.DEVNULL,
            )
            _wait_for_llm(host, port)
            return (server_url,)
        if not wait_for_server(host, port, time_out):
            raise RuntimeError("llama_cpp.server failed to start")

        return (server_url,)


# -----------------------------------------------------------------------------
# Node 2: Llama.cpp Generate (OpenAI-compatible)
# -----------------------------------------------------------------------------


class LlamaCppGenerateNode:
    """
    Stateless generation node for llama-cpp-python server.
    Uses /v1/completions endpoint.
    """

    def __init__(self):
        self.LLM_CACHE = LLMCache()

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "server_url": ("STRING", {}),
                "prompt": ("STRING", {"multiline": True}),
                "max_tokens": (
                    "INT",
                    {"default": 256, "min": 1, "max": 8192},
                ),
                "temperature": (
                    "FLOAT",
                    {"default": 0.7, "min": 0.0, "max": 2.0},
                ),
                "seed": ("INT", {"default": 1000, "min": 0, "max": 1_000_000}),
            },
            "optional": {
                "top_p": (
                    "FLOAT",
                    {"default": 0.95, "min": 0.0, "max": 1.0},
                ),
                "stop": (
                    "STRING",
                    {"default": ""},
                ),
            },
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("text",)

    FUNCTION = "run"
    CATEGORY = "LLM / llama.cpp"

    def run(
        self,
        server_url,
        prompt,
        max_tokens,
        temperature,
        seed: int,
        top_p=0.95,
        stop="",
    ):
        messages = [
            {
                "role": "system",
                "content": "You are creating a propmt for a text-2-image model. Only respond with the prompt, do not add any extra commentary.",
            },
            {"role": "user", "content": prompt},
        ]
        print(f"Messages: {messages}")
        payload = {
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
        }

        cache_hit = (
            self.LLM_CACHE.prompt == prompt
            and self.LLM_CACHE.seed == seed
            and self.LLM_CACHE.answer is not None
        )

        if cache_hit:
            return self.LLM_CACHE.answer

        text = _send_payload(server_url, payload)

        self.LLM_CACHE.prompt = prompt
        self.LLM_CACHE.seed = seed
        self.LLM_CACHE.answer = text

        return (text,)
