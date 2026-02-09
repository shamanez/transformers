#!/usr/bin/env python

import sys
from pathlib import Path
import inspect
import re


def _ensure_local_transformers_importable() -> None:
    repo_root = Path(__file__).resolve().parent
    src_dir = repo_root / "src"
    if (src_dir / "transformers").is_dir():
        sys.path.insert(0, str(src_dir))


def main() -> None:
    from transformers import AutoModel, GPT2Tokenizer, SSN1Config, SSN1ForCausalLM, AutoModelForCausalLM

    print (inspect.getfile(SSN1ForCausalLM))

    config = SSN1Config(
        vocab_size=50257,
        bos_token_id=50256,
        eos_token_id=50256,
        pad_token_id=50256,
    )
    ssn_model = SSN1ForCausalLM(config)

    # Load the model from HuggingFace
    # ssn_model = AutoModelForCausalLM.from_pretrained("gshasiri/ssn-for-vllm")



    def _is_layer0_weight(name: str) -> bool:
        return any(
            pat in name
            for pat in (
                "layers.0.",
                "model.layers.0.",
                "h.0.",
                "block.0.",
                "blocks.0.",
                "decoder.layers.0.",
                "encoder.layers.0.",
            )
        )

    def _is_final_norm_weight(name: str) -> bool:
        lower = name.lower()
        if not ("norm" in lower or "ln_f" in lower or "layernorm" in lower):
            return False
        # Exclude per-layer norms like `layers.12.*`, `h.0.*`, etc.
        return re.search(r"(?:^|\.)(layers|model\.layers|h|block|blocks|decoder\.layers|encoder\.layers)\.\d+\.", name) is None

    state_dict = ssn_model.state_dict()

    print("\nExample layer weights (layer 0) (name -> shape):")
    for name, tensor in sorted((k, v) for k, v in state_dict.items() if _is_layer0_weight(k)):
        print(f"  {name}: {tuple(tensor.shape)}")

    print("\nFinal norm weights (name -> shape):")
    for name, tensor in sorted((k, v) for k, v in state_dict.items() if _is_final_norm_weight(k)):
        print(f"  {name}: {tuple(tensor.shape)}")

    # print(config)

    # print(type(ssn_model).__name__)
    # print(type(ssn_model.config).__name__)


if __name__ == "__main__":
    _ensure_local_transformers_importable()
    main()
