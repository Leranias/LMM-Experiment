"""Model components for Qwen 1-Bit + Mamba-Context + Engram-Table."""

from .bitlinear import BitLinear, Int8TernaryLinearFn, RMSNorm, should_use_int8_mm
from .chunked_ce import (
    ChunkedLinearCrossEntropyFn,
    chunked_linear_cross_entropy,
    resolve_chunked_ce_chunk_size,
)
from .dummy_model import DummyQwenHybridModel, HybridBitMambaEngramModel
from .engram import EngramTable
from .mamba_adapter import MambaContextAdapter
from .mla import MLAKVCache, MultiHeadLatentAttention
from .packed import (
    PACKED_FORMAT_VERSION,
    PackedBitLinear,
    PackedEngramEmbedding,
    PackedLowRankBitLinear,
    load_packed_checkpoint,
    pack_model_for_inference,
    pack_ternary_2bit,
    save_packed_checkpoint,
    unpack_ternary_2bit,
)
from .sub1bit import CodebookLinear, LowRankBitLinear

__all__ = [
    "BitLinear",
    "Int8TernaryLinearFn",
    "should_use_int8_mm",
    "ChunkedLinearCrossEntropyFn",
    "chunked_linear_cross_entropy",
    "resolve_chunked_ce_chunk_size",
    "CodebookLinear",
    "LowRankBitLinear",
    "PACKED_FORMAT_VERSION",
    "PackedBitLinear",
    "PackedLowRankBitLinear",
    "PackedEngramEmbedding",
    "pack_ternary_2bit",
    "unpack_ternary_2bit",
    "pack_model_for_inference",
    "save_packed_checkpoint",
    "load_packed_checkpoint",
    "RMSNorm",
    "EngramTable",
    "MambaContextAdapter",
    "MLAKVCache",
    "MultiHeadLatentAttention",
    "DummyQwenHybridModel",
    "HybridBitMambaEngramModel",
]
