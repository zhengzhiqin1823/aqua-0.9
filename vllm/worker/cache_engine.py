from typing import List

import torch

from vllm.attention import get_attn_backend
from vllm.config import CacheConfig, DeviceConfig, ModelConfig, ParallelConfig
from vllm.logger import init_logger
from vllm.utils import (STR_DTYPE_TO_TORCH_DTYPE, LayerBlockType, get_dtype_size, is_pin_memory_available)
import os

# Optional: If aqua is not always present, use try-import
try:
    import aqua
    AQUA_AVAILABLE = True
except ImportError:
    AQUA_AVAILABLE = False

logger = init_logger(__name__)


class CacheEngine:
    """Manages the KV cache, supporting local and Aqua remote swap."""

    def __init__(
        self,
        cache_config: CacheConfig,
        model_config: ModelConfig,
        parallel_config: ParallelConfig,
        device_config: DeviceConfig,
    ) -> None:
        self.cache_config = cache_config
        self.model_config = model_config
        self.parallel_config = parallel_config
        self.device_config = device_config

        self.head_size = model_config.get_head_size()
        self.num_attention_layers = model_config.get_num_layers_by_block_type(
            parallel_config, LayerBlockType.attention)
        self.num_kv_heads = model_config.get_num_kv_heads(parallel_config)

        self.block_size = cache_config.block_size
        self.num_gpu_blocks = cache_config.num_gpu_blocks
        if self.num_gpu_blocks:
            self.num_gpu_blocks //= parallel_config.pipeline_parallel_size
        self.num_cpu_blocks = cache_config.num_cpu_blocks
        if self.num_cpu_blocks:
            self.num_cpu_blocks //= parallel_config.pipeline_parallel_size

        if cache_config.cache_dtype == "auto":
            self.dtype = model_config.dtype
        else:
            self.dtype = STR_DTYPE_TO_TORCH_DTYPE[cache_config.cache_dtype]

        # Get attention backend.
        self.attn_backend = get_attn_backend(self.head_size,
                                             model_config.dtype,
                                             cache_config.cache_dtype,
                                             self.block_size,
                                             model_config.is_attention_free,
                                             use_mla=model_config.use_mla)

        # Initialize GPU cache as usual
        self.gpu_cache = self._allocate_kv_cache(
            self.num_gpu_blocks, self.device_config.device_type)

        # Aqua swap support
        self.cpu_cache = None
        self.remote_cache = None

        # enable_aqua_swap 是自定义的cache_config参数
        self.enable_aqua_swap = getattr(self.cache_config, "enable_aqua_swap", False)

        if self.enable_aqua_swap and AQUA_AVAILABLE:
            remote_swap_space_policy = aqua.dynamic_policy.dynamic_policy("localhost", 8070)
            aqua.responsive_manager.set_policy(remote_swap_space_policy)
            self.remote_cache = self._allocate_remote_kv_cache("cpu")
            # 如需本地CPU缓存可开启下面代码
            # self.cpu_cache = self._allocate_kv_cache(self.num_cpu_blocks, "cpu")
        else:
            # 标准本地CPU缓存
            self.cpu_cache = self._allocate_kv_cache(self.num_cpu_blocks, "cpu")

    def _allocate_kv_cache(
        self,
        num_blocks: int,
        device: str,
    ) -> List[torch.Tensor]:
        """Allocates KV cache on the specified device (stride order compatible)."""
        kv_cache_generic_shape = self.attn_backend.get_kv_cache_shape(
            num_blocks, self.block_size, self.num_kv_heads, self.head_size)
        pin_memory = is_pin_memory_available() if device == "cpu" else False
        kv_cache: List[torch.Tensor] = []
        try:
            kv_cache_stride_order = self.attn_backend.get_kv_cache_stride_order()
        except (AttributeError, NotImplementedError):
            kv_cache_stride_order = tuple(range(len(kv_cache_generic_shape)))

        kv_cache_allocation_shape = tuple(kv_cache_generic_shape[i] for i in kv_cache_stride_order)

        for _ in range(self.num_attention_layers):
            layer_kv_cache = torch.zeros(
                kv_cache_allocation_shape,
                dtype=self.dtype,
                pin_memory=pin_memory,
                device=device).permute(*kv_cache_stride_order)
            kv_cache.append(layer_kv_cache)
        
        # for i, t in enumerate(kv_cache):
        #     print(f"Layer {i} kv_cache shape: {t.shape}, storage size: {t.untyped_storage().size()}")   
        return kv_cache

    # Aqua remote KV cache allocation (respond tensor)
    def _allocate_remote_kv_cache(
        self,
        device: str,
    ) -> List["aqua.responsive_tensor"]:
        kv_cache_shape = self.attn_backend.get_kv_cache_shape(
            self.num_cpu_blocks, self.block_size, self.num_kv_heads, self.head_size)
        kv_cache: List[aqua.responsive_tensor] = []
        temp_tensors = []
        logger.info("Allocating remote cache: {}".format(os.environ.get("CUDA_VISIBLE_DEVICES", "")))
        logger.info(f"Default device: {torch.cuda.current_device()}")
        for _ in range(self.num_attention_layers):
            temp_tensor = torch.empty(kv_cache_shape, dtype=self.dtype, device=device)
            temp_tensors.append(temp_tensor)
        logger.info("try to allocate remote kv cache in vllm Cache_engine.py")
        kv_cache.extend(aqua.responsive_manager.to_responsive_tensors(temp_tensors))
        for temp_tensor in temp_tensors:
            del temp_tensor
        return kv_cache

    def get_remote_cache_torch_tensors(self) -> List[torch.Tensor]:
        if not self.remote_cache:
            return []
        return [x.to_torch_tensor() for x in self.remote_cache]

    def respond(self):
        if AQUA_AVAILABLE:
            aqua.responsive_manager.respond()

    def swap_in(self, src_to_dst: torch.Tensor) -> None:
        if self.enable_aqua_swap and AQUA_AVAILABLE:
            logger.info(f"remote cache tensor devices: {self.remote_cache[0].active_device if self.remote_cache else 'N/A'}")
            src_to_dst = src_to_dst.to(self.device_config.device_type)
            self.attn_backend.aqua_swap_in(self.gpu_cache, self.get_remote_cache_torch_tensors(), src_to_dst)
        else:
            for i in range(self.num_attention_layers):
                self.attn_backend.swap_blocks(self.cpu_cache[i], self.gpu_cache[i], src_to_dst)

    def swap_out(self, src_to_dst: torch.Tensor) -> None:
        if self.enable_aqua_swap and AQUA_AVAILABLE:
            src_to_dst = src_to_dst.to(self.device_config.device_type)
            self.attn_backend.aqua_swap_out(self.gpu_cache, self.get_remote_cache_torch_tensors(), src_to_dst)
        else:
            for i in range(self.num_attention_layers):
                self.attn_backend.swap_blocks(self.gpu_cache[i], self.cpu_cache[i], src_to_dst)

    def copy(self, src_to_dsts: torch.Tensor) -> None:
        self.attn_backend.copy_blocks(self.gpu_cache, src_to_dsts)

    @staticmethod
    def get_cache_block_size(
        cache_config: CacheConfig,
        model_config: ModelConfig,
        parallel_config: ParallelConfig,
    ) -> int:
        head_size = model_config.get_head_size()
        num_heads = model_config.get_num_kv_heads(parallel_config)
        num_attention_layers = model_config.get_num_layers_by_block_type(
            parallel_config, LayerBlockType.attention)

        if cache_config.cache_dtype == "auto":
            dtype = model_config.dtype
        else:
            dtype = STR_DTYPE_TO_TORCH_DTYPE[cache_config.cache_dtype]

        key_cache_entry = num_heads * head_size
        value_cache_entry = key_cache_entry if not getattr(model_config, "use_mla", False) else 0
        total = num_attention_layers * cache_config.block_size * (key_cache_entry + value_cache_entry)
        dtype_size = get_dtype_size(dtype)
        return dtype_size * total