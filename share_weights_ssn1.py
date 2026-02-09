from transformers import AutoModelForCausalLM, GPT2Tokenizer,SSN1ForCausalLM, SSN1Config, LlamaConfig
import torch
import inspect

from transformers import AutoTokenizer
print (inspect.getfile(LlamaConfig))


# Load the tokenizer (GPT-2)
tokenizer = AutoTokenizer.from_pretrained("gshasiri/ssn-cpt-liger")

# Load the model from HuggingFace
model = AutoModelForCausalLM.from_pretrained("gshasiri/ssn-cpt-liger")


print(model.config)


# Set pad token to eos token (GPT-2 doesn't have a pad token by default)
# tokenizer.pad_token = tokenizer.eos_token

# Move model to GPU if available
device = "cuda" if torch.cuda.is_available() else "cpu"
model = model.to(device)

# Test prompt
prompt = "Once uppon a time"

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

print(f"Generated1: {generated_text}")


# Load the weights into SSN1ForCausalLM
config = SSN1Config()
config = SSN1Config(
    vocab_size=50257,
    bos_token_id=50256,
    eos_token_id=50256,
    pad_token_id=50256,
    use_cache=False,
    tie_word_embeddings=False,  
)
ssn_model = SSN1ForCausalLM(config)

state_dict = model.state_dict()
ssn_model.load_state_dict(state_dict, strict=True)


print(ssn_model.config)

print("Weights loaded into SSN1ForCausalLM!")




# Generate text
with torch.no_grad():
    outputs = ssn_model.generate(
        **inputs,
        max_new_tokens=50,
        do_sample=False,
        temperature=0.7,
        top_p=0.9,
        pad_token_id=tokenizer.eos_token_id,
    )

# Decode and print the generated text
generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)

print(f"\nInput: {prompt}")
print(f"Generated: {generated_text}")


#Push model and tokenizer to HuggingFace Hub
ssn_model.push_to_hub("gshasiri/ssn-for-vllm")
tokenizer.push_to_hub("gshasiri/ssn-for-vllm")