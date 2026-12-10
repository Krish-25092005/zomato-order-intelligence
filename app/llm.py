"""Local deterministic decoding. No API credentials or hosted inference."""
from functools import lru_cache
from pathlib import Path
import json

ROOT = Path(__file__).resolve().parents[1]
MODEL_ID = 'Qwen/Qwen2.5-0.5B-Instruct'
CONFIG = ROOT / 'app' / 'support_config.json'


def settings():
    return json.loads(CONFIG.read_text(encoding='utf-8'))


@lru_cache(maxsize=1)
def load_model():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.manual_seed(42)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, dtype=torch.float32, trust_remote_code=False
    ).to('cpu').eval()
    return tokenizer, model


def generate_text(system, user, max_new_tokens=64):
    import torch
    tokenizer, model = load_model()
    inputs = tokenizer.apply_chat_template(
        [{'role': 'system', 'content': system}, {'role': 'user', 'content': user}],
        tokenize=True, add_generation_prompt=True, return_tensors='pt', return_dict=True
    )
    with torch.inference_mode():
        output = model.generate(**inputs, do_sample=False,
                                max_new_tokens=max_new_tokens,
                                pad_token_id=tokenizer.eos_token_id)
    return tokenizer.decode(output[0, inputs['input_ids'].shape[1]:], skip_special_tokens=True).strip()


if __name__ == '__main__':
    print('Loading', MODEL_ID, flush=True)
    print(generate_text('Reply with exactly the word OK.', 'Confirm readiness.', 8))
    print('LOCAL MODEL SMOKE TEST COMPLETE')
