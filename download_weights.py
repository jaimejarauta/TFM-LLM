from transformers import AutoModelForCausalLM, AutoTokenizer

# Specify the model name
model_name = "meta-llama/Llama-2-7b-hf"

# Load the model and tokenizer
model = AutoModelForCausalLM.from_pretrained(model_name)
tokenizer = AutoTokenizer.from_pretrained(model_name)
