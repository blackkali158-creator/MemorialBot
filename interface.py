import torch
import os
import gc

# ---------------- Configuration ----------------
text = ("Hey guys I am Ms Pratiksha Borate whole heartedly welcome to all currently I am pursuing Bachelors of Engineering from JIT college and I have hands on experience about a data science So good bye bye see you tata")
save_dir = "output"
model_dir = "pretrained_models/Spark-TTS-0.5B"
prompt_speech_path = "Input_audio/pratiksha_borate_clip.wav"
prompt_text = "hi how are you"

# Maximum words per chunk (to reduce memory load)
MAX_WORDS = 20

# ---------------- Device selection ----------------
def select_device(required_mem_gb=3.5):
    """Select GPU if enough free memory, else CPU."""
    if torch.cuda.is_available():
        free_mem = torch.cuda.get_device_properties(0).total_memory - torch.cuda.memory_allocated(0)
        free_mem_gb = free_mem / (1024 ** 3)
        if free_mem_gb >= required_mem_gb:
            print(f"[INFO] Using GPU with {free_mem_gb:.2f} GB free")
            return 0
    print("[INFO] Using CPU due to low GPU memory")
    return -1

device = select_device()

# ---------------- Utility functions ----------------
def split_text(text, max_words=MAX_WORDS):
    words = text.split()
    for i in range(0, len(words), max_words):
        yield " ".join(words[i:i + max_words])

def run_chunk(chunk):
    # Clear GPU memory before running inference
    torch.cuda.empty_cache()
    gc.collect()
    
    command = (
        f'python -m cli.inference '
        f'--text "{chunk}" '
        f'--device {device} '
        f'--save_dir {save_dir} '
        f'--model_dir {model_dir} '
        f'--prompt_speech_path {prompt_speech_path} '
        f'--prompt_text "{prompt_text}"'
    )
    os.system(command)

# ---------------- Main Inference Loop ----------------
for chunk in split_text(text):
    print(f"[INFO] Processing chunk: {chunk}")
    run_chunk(chunk)
