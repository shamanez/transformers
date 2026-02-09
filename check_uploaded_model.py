from transformers import AutoModelForCausalLM, GPT2Tokenizer,SSN1ForCausalLM, SSN1Config, LlamaConfig
import torch
import inspect

from transformers import AutoTokenizer
print (inspect.getfile(SSN1Config))


# Load the tokenizer (GPT-2)
tokenizer = AutoTokenizer.from_pretrained("gshasiri/ssn-cpt-liger")
# Load the model from HuggingFace
model = AutoModelForCausalLM.from_pretrained("gshasiri/ssn-for-vllm")

# Set pad token to eos token (GPT-2 doesn't have a pad token by default)
# tokenizer.pad_token = tokenizer.eos_token

# Move model to GPU if available
device = "cuda" if torch.cuda.is_available() else "cpu"
model = model.to(device)

# Test prompt
prompt = "I like to play"

# Tokenize input
inputs = tokenizer(prompt, return_tensors="pt").to(device)

# Generate text
with torch.no_grad():
    outputs = model.generate(
        **inputs,
        max_new_tokens=50,
        do_sample=False,
        temperature=0.7,
        top_p=0.9,
        pad_token_id=tokenizer.eos_token_id,
    )

# Decode and print the generated text
generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)

print("Generated Text:\n", generated_text)