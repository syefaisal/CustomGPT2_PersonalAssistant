import requests
import torch
import tiktoken
# from gptModule import GPTModel, generate_text_simple
from gpt_download import download_and_load_gpt2
from gptModule import (
    GPTModel,
    generate,
    text_to_token_ids,
    token_ids_to_text,
    get_relevant_device
)

# Initialize the model
CHOOSE_MODEL = "gpt2-medium (355M)"

INPUT_PROMPT = "Every effort moves"

BASE_CONFIG = {
    "vocab_size": 50257,
    "context_length": 1024,
    "drop_rate": 0.0,
    "qkv_bias": True
}

model_configs = {
    "gpt2-small (124M)": {"emb_dim": 768, "n_layers": 12, "n_heads": 12},
    "gpt2-medium (355M)": {"emb_dim": 1024, "n_layers": 24, "n_heads": 16},
    "gpt2-large (774M)": {"emb_dim": 1280, "n_layers": 36, "n_heads": 20},
    "gpt2-xl (1558M)": {"emb_dim": 1600, "n_layers": 48, "n_heads": 25},
}

BASE_CONFIG.update(model_configs[CHOOSE_MODEL])
# Load the state dict with strict=False to ignore size mismatches
GPT355M_Instruct_model = GPTModel(BASE_CONFIG)
device = get_relevant_device()
# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
GPT355M_Instruct_model.to(device)
try:
    GPT355M_Instruct_model.load_state_dict(torch.load("gpt2-medium355M-sft.pth", map_location=torch.device('mps')))
except Exception as e:
    print(f"Error loading model state dict: {e}")
    # try:
    #     model_size = CHOOSE_MODEL.split(" ")[-1].lstrip("(").rstrip(")")
    #     settings, params = download_and_load_gpt2(
    #         model_size=model_size,
    #         models_dir="gpt2"
    #     )
    # except requests.exceptions.RequestException as e:
    #     print(f"Failed to download file: {e}")
    
GPT355M_Instruct_model.eval();

# Load the tokenizer
tokenizer  =tiktoken.get_encoding("gpt2")


def format_input(entry):
    instruction_text = (
        f"Below is an instruction that describes a task. "
        f"Write a response that appropriately completes the request."
        f"\n\n### Instruction:\n{entry['instruction']}"
    )
    input_text = f"\n\n### Input:\n{entry['input']}" if entry["input"] else ""
    return instruction_text + input_text

# Define the generate function
def generate_response(entry):
    input_text = format_input(entry)
    print(f"\nLoading GPT355M_Instruct_model:\n>> ")
    token_ids = generate(
        model=GPT355M_Instruct_model,
        idx=text_to_token_ids(input_text, tokenizer).to(device),
        # max_new_tokens=256,
        max_new_tokens=512,
        context_size=BASE_CONFIG["context_length"],
        eos_id=50256
    )
    generated_text = token_ids_to_text(token_ids, tokenizer)
    response_text = (
        generated_text[len(input_text):]
        .replace("### Response:", "")
        .strip()
    )

    print(input_text)
    print(f"\nCorrect response:\n>> {entry['output']}")
    print(f"\nModel response:\n>> {response_text.strip()}")
    print("-------------------------------------")