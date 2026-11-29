"""Model / tokenizer loading. PA4_FAKE=1 swaps in tiny random Qwen2 models and a locally trained tokenizer so that every
notebook can be smoke-tested offline on CPU (used by the author's CI only; never for reported results)."""
from __future__ import annotations

import os

import torch

FAKE = os.environ.get("PA4_FAKE", "0") == "1"

QWEN_CHAT_TEMPLATE = (
    "{% for message in messages %}{% if loop.first and message['role'] != 'system' %}<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n{% endif %}"
    "<|im_start|>{{ message['role'] }}\n{{ message['content'] }}<|im_end|>\n{% endfor %}"
    "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}")

_FAKE_SIZES = {  # model_id -> (hidden, layers, heads, kv_heads, intermediate)
    "Qwen/Qwen2.5-1.5B": (128, 4, 4, 2, 384),
    "Qwen/Qwen2.5-1.5B-Instruct": (256, 4, 4, 2, 512),
    "Qwen/Qwen2.5-0.5B-Instruct": (64, 2, 2, 1, 256),
}
_TOK = None


def _fake_tokenizer():
    global _TOK
    if _TOK is not None:
        return _TOK
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast

    from .data import _FILLER_TOPICS

    corpus = _FILLER_TOPICS * 20 + [f"The access code for vault A{i} is {10000 + 37 * i}." for i in range(200)] + \
             ["Question: What is 12 plus 30? Answer: 42. #### 42"] * 50
    tk = Tokenizer(models.BPE(unk_token="<unk>"))
    tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tk.decoder = decoders.ByteLevel()
    tr = trainers.BpeTrainer(vocab_size=600, special_tokens=["<unk>", "<|endoftext|>", "<|im_start|>", "<|im_end|>"],
                             initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
    tk.train_from_iterator(corpus, tr)
    t = PreTrainedTokenizerFast(tokenizer_object=tk, unk_token="<unk>", eos_token="<|im_end|>", pad_token="<|endoftext|>",
                                additional_special_tokens=["<|im_start|>", "<|im_end|>"])
    t.chat_template = QWEN_CHAT_TEMPLATE
    _TOK = t
    return t


def load_tokenizer(model_id: str):
    if FAKE:
        return _fake_tokenizer()
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def load_model(model_id: str, dtype=torch.float16, device=None, attn="sdpa", seed=0):
    from transformers import AutoModelForCausalLM, Qwen2Config, Qwen2ForCausalLM

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    if FAKE:
        h, L, nh, kv, inter = _FAKE_SIZES.get(model_id, (128, 2, 4, 2, 256))
        tok = _fake_tokenizer()
        cfg = Qwen2Config(vocab_size=len(tok), hidden_size=h, num_hidden_layers=L, num_attention_heads=nh, num_key_value_heads=kv,
                          intermediate_size=inter, max_position_embeddings=8192, tie_word_embeddings=True,
                          eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id, attn_implementation=attn)
        torch.manual_seed(seed + sum(map(ord, model_id)))
        m = Qwen2ForCausalLM(cfg)
        dt = torch.float32 if device == "cpu" else dtype
        return m.to(device=device, dtype=dt).eval()
    m = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype, attn_implementation=attn)
    return m.to(device).eval()
