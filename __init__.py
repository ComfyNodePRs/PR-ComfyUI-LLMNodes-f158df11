from .llama_cpp_nodes import LlamaCppPythonServerNode, LlamaCppGenerateNode
from .ollama_nodes import (
    OllamaServerNode,
    OllamaGenerateNode,
    OllamaBatchGenerateNode,
    OllamaCaptionImages,
    OllamaBatchCaptionImages,
)

from .helper_nodes import (
    BatchImageUpload,
    CaptionSaveNode,
    CaptionSelectNode,
    CaptionLoadNode,
    PromptBuilderNode,
)

# -----------------------------------------------------------------------------
# ComfyUI registration
# -----------------------------------------------------------------------------

NODE_CLASS_MAPPINGS = {
    # Llama.cpp
    "LlamaCppPythonServerNode": LlamaCppPythonServerNode,
    "LlamaCppGenerateNode": LlamaCppGenerateNode,
    # Ollama
    "OllamaServerNode": OllamaServerNode,
    "OllamaGenerateNode": OllamaGenerateNode,
    "OllamaBatchGenerateNode": OllamaBatchGenerateNode,
    "OllamaCaptionImages": OllamaCaptionImages,
    "OllamaBatchCaptionImages": OllamaBatchCaptionImages,
    # Helper nodes
    "BatchImageUpload": BatchImageUpload,
    "CaptionSaveNode": CaptionSaveNode,
    "CaptionSelectNode": CaptionSelectNode,
    "CaptionLoadNode": CaptionLoadNode,
    "PromptBuilderNode": PromptBuilderNode,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    # Llama.cpp
    "LlamaCppPythonServerNode": "Llama.cpp Python Server",
    "LlamaCppGenerateNode": "Llama.cpp Generate",
    # Ollama
    "OllamaServerNode": "Ollama Server",
    "OllamaGenerateNode": "Ollama Generate",
    "OllamaBatchGenerateNode": "Ollama Batch Generate",
    "OllamaCaptionImages": "Ollama Caption Images",
    "OllamaBatchCaptionImages": "Ollama Batch Caption Images",
    # Helper nodes
    "BatchImageUpload": "Batch Image Upload",
    "CaptionSaveNode": "Caption Save Node",
    "CaptionSelectNode": "Caption Select Node",
    "CaptionLoadNode": "Caption Load Node",
    "PromptBuilderNode": "Prompt Builder Node",
}


__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
