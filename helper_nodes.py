import os
import re
from typing import Iterable


#######################################################
# Utilities
#######################################################


def _read_dir_to_list(captions_dir: str, captions: list = []):
    paths = [os.path.join(captions_dir, file) for file in os.listdir(captions_dir)]
    for p in paths:
        with open(p, "r", encoding="utf-8") as file:
            text = file.read()
            if text not in captions:
                captions.append(text)
    return captions


def _read_file_to_list(captions_file: str, captions: list = []):
    try:
        with open(captions_file, "r") as f:
            data = [
                line.strip() for line in f
            ]  # Read lines and remove trailing newline characters
        data = [d for d in data if d != []]
        captions += data
        return captions
    except FileNotFoundError:
        print(f"File not found: {captions_file}")
        return []
    except Exception as e:
        print(f"Error reading from file: {e}")
        return []


def max_index_for_prefix(files: Iterable[str], prefix: str) -> int:
    """
    Returns the maximum numeric index for filenames of the form:
    <prefix>_<number>.<ext>

    Example:
        files = ["testA_1.txt", "testA_2.txt", "testA_3.txt", "testB_1.txt"]
        max_index_for_prefix(files, "testA") -> 3
        max_index_for_prefix(files, "testB") -> 1

    Returns 0 if no matching files are found.
    """
    pattern = re.compile(rf"^{re.escape(prefix)}_(\d+)\.")
    max_idx = 0

    for f in files:
        m = pattern.match(f)
        if m:
            idx = int(m.group(1))
            if idx > max_idx:
                max_idx = idx

    return max_idx


#######################################################
# Batch Image Upload Node
#######################################################


class BatchImageUpload:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "source_dir": ("STRING",),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("images",)
    FUNCTION = "run"
    CATEGORY = "Image/Batch"

    def run(self, images):
        # images is already [B, H, W, C]
        return (images,)


#######################################################
# Prompt Save Node
#######################################################
class CaptionSaveNode:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "captions": ("STRING", {"default": ""}),
                "output_dir": ("STRING", {"default": ""}),
                "prefix": ("STRING", {"default": ""}),
            }
        }

    RETURN_TYPES = ()
    OUTPUT_NODE = True
    FUNCTION = "run"
    CATEGORY = "LLM/Utils"

    def run(self, captions, output_dir, prefix):
        os.makedirs(output_dir, exist_ok=True)
        files = os.listdir(output_dir)
        print(f"OUTPUT: {output_dir}")
        print(f"PROMPTS: {captions}")

        if files:
            index = max_index_for_prefix(files, prefix) + 1
        else:
            index = 0

        if isinstance(captions, str):
            captions = [captions]

        for c in captions:
            file_path = os.path.join(output_dir, f"{prefix}_{index}.txt")
            with open(file_path, "w", encoding="utf-8") as f:
                f.write(c)
            index += 1

        return ()


#######################################################
# Batch load prompts
#######################################################
class CaptionLoadNode:
    def __init__(self):
        self.captions = []
        self.captions_dir_or_file = ""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "captions_dir_or_file": ("STRING", {"default": ""}),
            }
        }

    FUNCTION = "run"
    CATEGORY = "LLM/Utils"
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("captions",)

    def run(self, captions_dir_or_file: str) -> list[str]:
        if self.captions_dir_or_file != captions_dir_or_file:
            self.captions_dir_or_file = captions_dir_or_file
            if os.path.isdir(captions_dir_or_file):
                self.captions = _read_dir_to_list(captions_dir_or_file, self.captions)
            elif os.path.isfile(captions_dir_or_file):
                self.captions = _read_file_to_list(captions_dir_or_file, self.captions)

        return (self.captions,)


#######################################################
# Select Captions
#######################################################
class CaptionSelectNode:
    def __init__(self):
        self.index = 0
        self.captions = []

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "captions": ("STRING", {"default": ""}),
                "seed": ("INT", {"default": 0}),
            }
        }

    FUNCTION = "run"
    CATEGORY = "Image/ Utils"
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("captions",)

    def _reset(self):
        self.captions = []
        self.index = 0

    def run(self, captions: list, seed: int):
        if self.captions != captions:
            self._reset()
            self.captions = captions

        try:
            caption = self.captions[seed]
        except IndexError as e:
            raise Exception(
                f"{e}. {len(captions)} captions found. Keep index within list length."
            )
        return (caption,)


#######################################################
# Prompt Builder.
#######################################################


class PromptBuilderNode:
    def __init__(self):
        pass

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "subject": ("STRING", {"default": "", "multiline": True}),
                "setting": ("STRING", {"default": "", "multiline": True}),
                "action": ("STRING", {"default": "", "multiline": True}),
                "style": ("STRING", {"default": "", "multiline": True}),
            }
        }

    FUNCTION = "run"
    CATEGORY = "LLM/Utils"
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("captions",)

    def run(self, subject: str, setting: str, action: str, style: str) -> str:
        prompt = ""
        if subject != "":
            prompt += f"Subject: {subject}\n\n"
        if setting != "":
            prompt += f"Setting: {setting}\n\n"
        if action != "":
            prompt += f"Action: {action}\n\n"
        if style != "":
            prompt += f"Style: {style}\n\n"
        return (prompt,)
