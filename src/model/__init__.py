"""Model components for Qwen 1-Bit + Mamba-Context + Engram-Table."""

from .bitlinear import BitLinear, Int8TernaryLinearFn, RMSNorm, should_use_int8_mm
from .chunked_ce import (
    ChunkedLinearCrossEntropyFn,
    chunked_linear_cross_entropy,
    resolve_chunked_ce_chunk_size,
)
from .hybrid_model import (
    DummyQwenHybridModel,
    HybridBitMambaEngramModel,
    HybridMLATransformer,
)
from .engram import EngramTable
from .engram_hadamard import HadamardInt4STEEngram
from .mamba_adapter import MambaContextAdapter
from .mla import MLAKVCache, MultiHeadLatentAttention
from .packed import (
    PACKED_FORMAT_VERSION,
    PackedBitLinear,
    PackedEngramEmbedding,
    PackedLowRankBitLinear,
    PackedTiedEmbedding,
    PackedTiedLMHead,
    load_packed_checkpoint,
    pack_model_for_inference,
    pack_ternary_2bit,
    pack_ternary_base3,
    save_packed_checkpoint,
    unpack_ternary_2bit,
    unpack_ternary_base3,
)
from .sub1bit import CodebookLinear, LowRankBitLinear
from .v3_hyperloop import HyperloopMLAStack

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
    "HadamardInt4STEEngram",
    "HyperloopMLAStack",
    "PackedTiedEmbedding",
    "PackedTiedLMHead",
    "pack_ternary_base3",
    "unpack_ternary_base3",
    "MambaContextAdapter",
    "MLAKVCache",
    "MultiHeadLatentAttention",
    "HybridMLATransformer",
    "DummyQwenHybridModel",
    "HybridBitMambaEngramModel",
]
