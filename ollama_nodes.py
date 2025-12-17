import os
import io
import base64
import numpy as np
import requests
import subprocess
from pathlib import Path
from dataclasses import dataclass
from typing import Optional
from PIL import Image

import torch


#######################################################
# Utilities
#######################################################


def image_tensor_to_base64(image_tensor) -> str:
    """
    image_tensor: ComfyUI IMAGE [B, H, W, C], values 0..1
    """
    img = image_tensor[0].cpu().numpy()
    img = (img * 255).astype(np.uint8)

    pil = Image.fromarray(img)
    buf = io.BytesIO()
    pil.save(buf, format="PNG")

    return base64.b64encode(buf.getvalue()).decode("utf-8")


def image_path_to_base64(image_path: str) -> str:
    with open(image_path, "rb") as img_file:
        img_b64 = base64.b64encode(img_file.read()).decode("utf-8")
        return img_b64


def get_text_path_for_image(
    image_path: str,
    image_root: str,
    text_root: str,
) -> Optional[Path]:
    img = Path(image_path)
    rel = img.relative_to(image_root)
    txt = Path(text_root) / rel.with_suffix(".txt")
    return txt


@dataclass
class LLMCache:
    prompt: Optional[str] = None
    seed: Optional[int] = None
    answer: Optional[str] = None


def get_ollama_models() -> list[str]:
    result = subprocess.run(
        ["ollama", "list"],
        capture_output=True,
        text=True,
        check=True,
    )

    lines = result.stdout.strip().splitlines()
    models = []
    for line in lines[1:]:
        if not line.strip():
            continue
        model_name = line.split()[0]
        models.append(model_name)

    return models


def ollama_generate(
    model: str,
    user_prompt: str,
    system_prompt: str,
    num_ctx: int,
    image=None,
    seed=None,
    temperature: float = 0.7,
    host: str = "http://127.0.0.1:11434",
) -> str:
    url = f"{host}/api/chat"
    options = {}
    if num_ctx is not None:
        options["num_ctx"] = num_ctx
    if seed is not None:
        options["seed"] = seed
    if temperature is not None:
        options["temperature"] = temperature

    system_message = {"role": "system", "content": system_prompt}
    user_message = {"role": "user", "content": user_prompt}
    if image is not None or image != "":
        print(f"TYPE: {type(image)}")
        if isinstance(image, str):
            image_b64 = image_path_to_base64(image)
        else:
            image_b64 = image_tensor_to_base64(image)
        user_message["images"] = [image_b64]

    payload = {
        "model": model,
        "messages": [
            system_message,
            user_message,
        ],
        "stream": False,
    }
    if options:
        payload["options"] = options

    resp = requests.post(url, json=payload, timeout=300)
    resp.raise_for_status()

    data = resp.json()
    return data["message"]["content"]


#######################################################
# Ollama Server Node
#######################################################


class OllamaServerNode:
    """
    Starts (or reuses) llama-cpp-python's HTTP server:
    python -m llama_cpp.server

    Outputs a server URL for downstream nodes.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "host": (
                    "STRING",
                    {"default": "127.0.0.1"},
                ),
                "port": (
                    "INT",
                    {"default": 11434, "min": 1, "max": 65535},
                ),
            }
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("server_url",)

    FUNCTION = "run"
    CATEGORY = "LLM /Ollama"

    def run(self, host, port):
        server_url = f"http://{host}:{port}"
        return (server_url,)


#######################################################
# Ollama Generate Node
#######################################################


class OllamaGenerateNode:
    """
    Stateless generation node for llama-cpp-python server.
    Uses /v1/completions endpoint.
    """

    def __init__(self):
        self.LLM_CACHE = LLMCache()

    @classmethod
    def INPUT_TYPES(cls):
        models = get_ollama_models()
        return {
            "required": {
                "server_url": ("STRING", {}),
                "model": (models,),
                "prompt": ("STRING", {"multiline": True}),
                "system_prompt": (
                    "STRING",
                    {
                        "multiline": True,
                        "default": "You are an assistant creating text-2-image prompts. Respond with only the prompt you generate.",
                    },
                ),
                "max_tokens": (
                    "INT",
                    {"default": 4096, "min": 1, "max": 8192},
                ),
                "temperature": (
                    "FLOAT",
                    {"default": 0.7, "min": 0.0, "max": 2.0},
                ),
                "seed": ("INT", {"default": 1000, "min": 0, "max": 1_000_000}),
            },
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("text",)

    FUNCTION = "run"
    CATEGORY = "LLM /Ollama"

    def run(
        self,
        server_url,
        model,
        prompt,
        system_prompt: str,
        max_tokens,
        temperature,
        seed: int,
    ):

        cache_hit = (
            self.LLM_CACHE.prompt == prompt
            and self.LLM_CACHE.seed == seed
            and self.LLM_CACHE.answer is not None
        )

        if cache_hit:
            return self.LLM_CACHE.answer

        text = ollama_generate(
            model,
            user_prompt=prompt,
            system_prompt=system_prompt,
            num_ctx=max_tokens,
            seed=seed,
            temperature=temperature,
            host=server_url,
        )
        self.LLM_CACHE.prompt = prompt
        self.LLM_CACHE.seed = seed
        self.LLM_CACHE.answer = text

        return (text,)


#######################################################
# Ollama Batch Generate Node
#######################################################
class OllamaBatchGenerateNode:
    def __init__(self):
        self.BATCH_CACHE = LLMCache()

    @classmethod
    def INPUT_TYPES(cls):
        models = get_ollama_models()
        return {
            "required": {
                "server_url": ("STRING", {}),
                "model": (models,),
                "prompt": ("STRING", {"multiline": True}),
                "system_prompt": (
                    "STRING",
                    {
                        "multiline": True,
                        "default": "You are an assistant creating text-2-image prompts. Respond with only the prompt you generate.",
                    },
                ),
                "num_batches": ("INT", {"min": 1, "max": 1_000}),
                "max_tokens": ("INT", {"default": 4096, "min": 1, "max": 8192}),
                "temperature": ("FLOAT", {"default": 0.7, "min": 0.0, "max": 2.0}),
                "seed": ("INT", {"default": 1000, "min": 0, "max": 1_000_000}),
            }
        }

    RETURN_TYPES = ("STRING",)
    FUNCTION = "run"
    CATEGORY = "LLM/Ollama"

    def run(
        self,
        server_url,
        model,
        prompt,
        system_prompt: str,
        num_batches: int,
        max_tokens,
        temperature,
        seed: int,
    ):

        prompts = {}
        cache_hit = (
            self.BATCH_CACHE.prompt == prompt
            and self.BATCH_CACHE.seed == seed
            and self.BATCH_CACHE.answer is not None
        )

        if cache_hit:
            return self.BATCH_CACHE.answer
        for i in range(0, num_batches):
            text = ollama_generate(
                model,
                user_prompt=prompt,
                system_prompt=system_prompt,
                num_ctx=max_tokens,
                seed=seed,
                temperature=temperature,
                host=server_url,
            )
            prompts[i] = text
        self.BATCH_CACHE.prompt = prompt
        self.BATCH_CACHE.seed = seed
        self.BATCH_CACHE.answer = prompts

        return (prompts,)


#######################################################
# Ollama Caption Images Node
#######################################################


class OllamaCaptionImages:

    def __init__(self):
        self.CAPTION_CACHE = LLMCache()

    @classmethod
    def INPUT_TYPES(cls):
        models = get_ollama_models()
        return {
            "required": {
                "server_url": ("STRING", {}),
                "image": ("IMAGE",),
                "model": (models,),
                "prompt": ("STRING", {"multiline": True}),
                "system_prompt": (
                    "STRING",
                    {
                        "multiline": True,
                        "default": "You are an assistant creating image-2-text prompts. Describe the image and respond with only the prompt you generate.",
                    },
                ),
                "max_tokens": ("INT", {"default": 4096, "min": 1, "max": 8192}),
                "temperature": ("FLOAT", {"default": 0.7, "min": 0.0, "max": 2.0}),
                "seed": ("INT", {"default": 1000, "min": 0, "max": 1_000_000}),
            }
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("captions",)
    FUNCTION = "run"
    CATEGORY = "LLM/Ollama"

    def run(
        self,
        image,
        server_url,
        model,
        prompt,
        system_prompt: str,
        max_tokens,
        temperature,
        seed: int,
    ):

        prompts = []
        print(f"IMAGES: {image}")
        cache_hit = (
            self.CAPTION_CACHE.prompt == prompt
            and self.CAPTION_CACHE.seed == seed
            and self.CAPTION_CACHE.answer is not None
        )

        if cache_hit:
            return self.CAPTION_CACHE.answer

        if not isinstance(image, list):
            image = [image]

        for i in image:
            text = ollama_generate(
                model,
                user_prompt=prompt,
                system_prompt=system_prompt,
                image=i,
                num_ctx=max_tokens,
                seed=seed,
                temperature=temperature,
                host=server_url,
            )
            prompts.append(text)
        self.CAPTION_CACHE.prompt = prompt
        self.CAPTION_CACHE.seed = seed
        self.CAPTION_CACHE.answer = prompts

        return (prompts,)


#######################################################
# Ollama Batch Caption Node
#######################################################
class OllamaBatchCaptionImages:
    def __init__(self):
        self.CAPTION_CACHE = LLMCache()

    @classmethod
    def INPUT_TYPES(cls):
        models = get_ollama_models() or [None]
        return {
            "required": {
                "server_url": ("STRING", {"default": "http://127.0.0.1:11434"}),
                "image_dir": ("STRING", {"default": ""}),
                "captions_dir": ("STRING", {"default": ""}),
                "model": (models,),
                "prompt": ("STRING", {"multiline": True}),
                "system_prompt": (
                    "STRING",
                    {
                        "multiline": True,
                        "default": "You are an assistant creating image-2-text prompts. Describe the image and respond with only the prompt you generate.",
                    },
                ),
                "max_tokens": ("INT", {"default": 4096, "min": 1, "max": 8192}),
                "temperature": ("FLOAT", {"default": 0.7, "min": 0.0, "max": 2.0}),
                "seed": ("INT", {"default": 1000, "min": 0, "max": 1_000_000}),
                "trigger_word": ("STRING", {"default": ""}),
            },
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("captions",)
    FUNCTION = "run"
    CATEGORY = "LLM/Ollama"

    def run(
        self,
        server_url: str,
        image_dir: str,
        captions_dir: str,
        model: str,
        prompt: str,
        system_prompt: str,
        max_tokens: int,
        temperature: float,
        seed: int,
        trigger_word: str,
    ) -> tuple[str]:
        image_files = [os.path.join(image_dir, file) for file in os.listdir(image_dir)]
        os.makedirs(image_dir, exist_ok=True)
        os.makedirs(captions_dir, exist_ok=True)
        responses = []
        for i in image_files:
            txt = get_text_path_for_image(
                image_path=i, image_root=image_dir, text_root=captions_dir
            )
            if not os.path.exists(txt):
                response = ollama_generate(
                    model,
                    user_prompt=prompt,
                    system_prompt=system_prompt,
                    image=i,
                    num_ctx=max_tokens,
                    seed=seed,
                    temperature=temperature,
                    host=server_url,
                )

                if trigger_word != "":
                    response = f"{trigger_word}, {response}"
                with open(txt, "w", encoding="utf-8") as file:
                    file.write(response)
                responses.append(response)
            else:
                with open(txt, "r", encoding="utf-8") as file:
                    responses.append(file.read())
        return (responses,)
