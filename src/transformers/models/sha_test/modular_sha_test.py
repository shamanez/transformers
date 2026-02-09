# Copyright 2026 the HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from ..llama.configuration_llama import LlamaConfig
from ..llama.modeling_llama import (
    LlamaAttention,
    LlamaDecoderLayer,
    LlamaForCausalLM,
    LlamaForQuestionAnswering,
    LlamaForSequenceClassification,
    LlamaForTokenClassification,
    LlamaMLP,
    LlamaModel,
    LlamaPreTrainedModel,
    LlamaRMSNorm,
    LlamaRotaryEmbedding,
)


class ShaTestConfig(LlamaConfig):
    pass


class ShaTestRMSNorm(LlamaRMSNorm):
    pass


class ShaTestRotaryEmbedding(LlamaRotaryEmbedding):
    pass


class ShaTestMLP(LlamaMLP):
    pass


class ShaTestAttention(LlamaAttention):
    pass


class ShaTestDecoderLayer(LlamaDecoderLayer):
    pass


class ShaTestPreTrainedModel(LlamaPreTrainedModel):
    pass


class ShaTestModel(LlamaModel):
    pass


class ShaTestForCausalLM(LlamaForCausalLM):
    pass


class ShaTestForSequenceClassification(LlamaForSequenceClassification):
    pass


class ShaTestForQuestionAnswering(LlamaForQuestionAnswering):
    pass


class ShaTestForTokenClassification(LlamaForTokenClassification):
    pass


__all__ = [
    "ShaTestConfig",
    "ShaTestForCausalLM",
    "ShaTestModel",
    "ShaTestPreTrainedModel",
    "ShaTestForSequenceClassification",
    "ShaTestForQuestionAnswering",
    "ShaTestForTokenClassification",
]
