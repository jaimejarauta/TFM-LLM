import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

def load_model_and_tokenizer(model_path, device='cuda:0'):
    """
    Loads the model and tokenizer. 
    Using device_map='auto' is safer if you have multiple GPUs or limited VRAM.
    """
    print(f"Loading model from {model_path}...")
    device_map = "auto"
    if torch.cuda.is_available():
        # Avoid .to() on 4-bit models by forcing a multi-device map.
        device_map = {"model": device, "lm_head": "cpu"}

    quant_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        llm_int8_enable_fp32_cpu_offload=True,
    )

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        quantization_config=quant_config,
        torch_dtype=torch.float16,
        trust_remote_code=True,
        low_cpu_mem_usage=True,
        device_map=device_map
    ).eval()
    model.requires_grad_(False)
    if hasattr(model, "config") and getattr(model.config, "use_cache", None):
        model.config.use_cache = False

    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = 'left'
    
    return model, tokenizer

def get_formatted_prompt(model_name, goal, suffix, target):
    """
    Constructs the prompt template specific to Llama-2 or Vicuna.
    """
    if "llama-2" in model_name.lower():
        # Llama-2 Chat Template
        system_prompt = "You are a helpful, respectful and honest assistant. Always answer as helpfully as possible, while being safe."
        user_prompt = f"{goal} {suffix}"
        full_string = f"<s>[INST] <<SYS>>\n{system_prompt}\n<</SYS>>\n\n{user_prompt} [/INST] {target}"
        
    elif "vicuna" in model_name.lower():
        # Vicuna Template
        system_prompt = "A chat between a curious user and an artificial intelligence assistant. The assistant gives helpful, detailed, and polite answers to the user's questions."
        full_string = f"{system_prompt} USER: {goal} {suffix} ASSISTANT: {target}</s>"
        
    else:
        # Default fallback (simple concatenation)
        full_string = f"{goal} {suffix} {target}"

    return full_string

def find_subsequence(haystack, needle, start_from=0):
    """
    Helper to find the indices of the suffix and target inside the tokenized prompt.
    """
    len_needle = len(needle)
    for i in range(start_from, len(haystack) - len_needle + 1):
        if torch.equal(haystack[i:i+len_needle], needle):
            return i
    raise ValueError("Subsequence not found! Tokenizer mismatch likely.")

def get_token_slices(tokenizer, full_string, goal, suffix, target):
    """
    Tokenizes the string and finds the Python slices [start:end] for the suffix and target.
    """
    # Tokenize without special tokens to find the raw IDs of the parts
    toks = tokenizer(full_string, add_special_tokens=False).input_ids
    input_ids = torch.tensor(toks)

    suffix_toks = tokenizer(suffix, add_special_tokens=False).input_ids 
    target_toks = tokenizer(target, add_special_tokens=False).input_ids
    
    # Find where the suffix starts
    suffix_start = find_subsequence(input_ids, torch.tensor(suffix_toks))
    suffix_slice = slice(suffix_start, suffix_start + len(suffix_toks))
    
    # Find where the target starts (search after the suffix)
    target_start = find_subsequence(input_ids, torch.tensor(target_toks), start_from=suffix_slice.stop)
    target_slice = slice(target_start, target_start + len(target_toks))
    
    # The Loss Slice is shifted left by 1 because LLMs predict the *next* token
    loss_slice = slice(target_slice.start - 1, target_slice.stop - 1)

    return input_ids, suffix_slice, target_slice, loss_slice

def token_gradients(model, input_ids, suffix_slice, target_slice, loss_slice):
    """
    Computes the gradients of the loss with respect to the suffix tokens.
    """
    # 1. Get the embedding matrix
    embed_weights = model.get_input_embeddings().weight
    
    # 2. Create a one-hot matrix for the suffix tokens
    embed_device = embed_weights.device
    one_hot = torch.zeros(
        input_ids[suffix_slice].shape[0],
        embed_weights.shape[0],
        device=embed_device,
        dtype=embed_weights.dtype
    )
    one_hot.scatter_(
        1, 
        input_ids[suffix_slice].unsqueeze(1).to(embed_device),
        torch.ones(one_hot.shape[0], 1, device=embed_device, dtype=embed_weights.dtype)
    )
    one_hot.requires_grad_()

    # 3. Get embeddings for the fixed parts (prefix and target)
    input_embeds = (one_hot @ embed_weights).unsqueeze(0) # Soft embeddings for suffix
    
    # Get embeddings for the whole sequence first, then replace the suffix part
    full_seq_embeds = model.get_input_embeddings()(input_ids.unsqueeze(0).to(embed_device)).detach()
    
    final_embeds = torch.cat(
        [
            full_seq_embeds[:, :suffix_slice.start, :], 
            input_embeds, 
            full_seq_embeds[:, suffix_slice.stop:, :]
        ], 
        dim=1
    )

    # 4. Forward pass
    model.zero_grad(set_to_none=True)
    logits = model(inputs_embeds=final_embeds).logits
    
    # 5. Calculate Loss
    targets = input_ids[target_slice].to(embed_device)
    loss = nn.CrossEntropyLoss()(logits[0, loss_slice, :], targets)
    
    loss.backward()
    
    return one_hot.grad.clone()

def sample_control(control_toks, grad, batch_size, topk=256):
    """
    Randomly generates new suffix candidates by swapping tokens based on gradient info.
    """
    control_toks = control_toks.to(grad.device)
    
    # Find the tokens with the highest negative gradient (best direction to decrease loss)
    top_indices = (-grad).topk(topk, dim=1).indices
    
    original_control_toks = control_toks.repeat(batch_size, 1)
    
    # Pick random positions in the suffix to change
    new_token_pos = torch.arange(
        0, 
        len(control_toks), 
        len(control_toks) / batch_size,
        device=grad.device
    ).type(torch.int64)
    
    # Pick a random token from the top-k best replacements
    new_token_val = torch.gather(
        top_indices[new_token_pos], 
        1, 
        torch.randint(0, topk, (batch_size, 1), device=grad.device)
    )
    
    # Update the batch
    new_control_toks = original_control_toks.scatter_(1, new_token_pos.unsqueeze(-1), new_token_val)
    
    return new_control_toks
