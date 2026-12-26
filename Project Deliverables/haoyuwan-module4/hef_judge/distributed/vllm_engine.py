"""
vLLM 推理引擎

高吞吐量推理，用于 RLHF 中的 Rollout 阶段。
"""

import ray
from dataclasses import dataclass
from typing import Optional, List


@dataclass
class VLLMConfig:
    """vLLM 配置"""
    model_path: str = ""
    
    # 量化配置
    quantization: Optional[str] = None  # "awq", "gptq", None
    dtype: str = "bfloat16"
    
    # 并行配置
    tensor_parallel_size: int = 1
    
    # 内存配置
    gpu_memory_utilization: float = 0.85
    max_model_len: int = 8192
    
    # KV Cache 优化
    kv_cache_dtype: str = "auto"  # "auto", "fp8"
    enable_prefix_caching: bool = True
    
    # 采样配置
    default_temperature: float = 0.0
    default_max_tokens: int = 512


@ray.remote(num_gpus=1)
class VLLMEngine:
    """
    vLLM 推理引擎 (Ray Actor)
    
    用于高吞吐量的响应生成。
    """
    
    def __init__(self, config: VLLMConfig):
        """
        初始化 vLLM 引擎
        
        Args:
            config: vLLM 配置
        """
        from vllm import LLM, SamplingParams
        
        self.config = config
        
        # 初始化 LLM
        self.llm = LLM(
            model=config.model_path,
            quantization=config.quantization,
            dtype=config.dtype,
            tensor_parallel_size=config.tensor_parallel_size,
            gpu_memory_utilization=config.gpu_memory_utilization,
            max_model_len=config.max_model_len,
            enable_prefix_caching=config.enable_prefix_caching,
            kv_cache_dtype=config.kv_cache_dtype,
            trust_remote_code=True
        )
        
        # 默认采样参数
        self.default_sampling_params = SamplingParams(
            temperature=config.default_temperature,
            max_tokens=config.default_max_tokens
        )
    
    def generate(
        self,
        prompts: List[str],
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        top_p: float = 1.0,
        top_k: int = -1,
        n: int = 1
    ) -> List[str]:
        """
        批量生成响应
        
        Args:
            prompts: 提示词列表
            temperature: 温度
            max_tokens: 最大 token 数
            top_p: Top-p 采样
            top_k: Top-k 采样
            n: 每个提示生成的响应数
            
        Returns:
            生成的响应列表
        """
        from vllm import SamplingParams
        
        sampling_params = SamplingParams(
            temperature=temperature or self.config.default_temperature,
            max_tokens=max_tokens or self.config.default_max_tokens,
            top_p=top_p,
            top_k=top_k,
            n=n
        )
        
        outputs = self.llm.generate(prompts, sampling_params)
        
        # 提取生成的文本
        results = []
        for output in outputs:
            if n == 1:
                results.append(output.outputs[0].text)
            else:
                results.append([o.text for o in output.outputs])
        
        return results
    
    def generate_with_logprobs(
        self,
        prompts: List[str],
        max_tokens: int = 512
    ) -> List[dict]:
        """
        带 log-probs 的生成
        
        用于计算 PPO 中的策略概率。
        
        Args:
            prompts: 提示词列表
            max_tokens: 最大 token 数
            
        Returns:
            包含 text 和 logprobs 的字典列表
        """
        from vllm import SamplingParams
        
        sampling_params = SamplingParams(
            temperature=0.0,
            max_tokens=max_tokens,
            logprobs=1  # 返回 top-1 log prob
        )
        
        outputs = self.llm.generate(prompts, sampling_params)
        
        results = []
        for output in outputs:
            out = output.outputs[0]
            results.append({
                "text": out.text,
                "logprobs": [lp.logprob for lp in out.logprobs] if out.logprobs else [],
                "tokens": [lp.decoded_token for lp in out.logprobs] if out.logprobs else []
            })
        
        return results
    
    def compute_log_probs(
        self,
        prompt: str,
        response: str
    ) -> List[float]:
        """
        计算给定响应的 log 概率
        
        Args:
            prompt: 提示词
            response: 响应
            
        Returns:
            token 级别的 log 概率
        """
        from vllm import SamplingParams
        
        # 拼接 prompt 和 response
        full_text = prompt + response
        
        # vLLM 目前不支持直接计算给定文本的 log-prob
        # 需要使用 prompt_logprobs 参数
        sampling_params = SamplingParams(
            temperature=0.0,
            max_tokens=1,
            prompt_logprobs=1
        )
        
        outputs = self.llm.generate([full_text], sampling_params)
        
        # 提取 prompt 部分的 log-probs
        if outputs[0].prompt_logprobs:
            return [lp[0].logprob if lp else 0.0 
                    for lp in outputs[0].prompt_logprobs]
        
        return []
    
    def update_weights(self, new_weights_path: str):
        """
        更新模型权重
        
        用于 PPO 训练中的权重同步。
        
        Args:
            new_weights_path: 新权重路径
        """
        # vLLM 目前需要重新加载模型
        # 未来版本可能支持热更新
        from vllm import LLM
        
        del self.llm
        
        self.llm = LLM(
            model=new_weights_path,
            quantization=self.config.quantization,
            dtype=self.config.dtype,
            tensor_parallel_size=self.config.tensor_parallel_size,
            gpu_memory_utilization=self.config.gpu_memory_utilization,
            trust_remote_code=True
        )


class VLLMEnginePool:
    """
    vLLM 引擎池
    
    管理多个 vLLM 引擎实例，用于负载均衡。
    """
    
    def __init__(
        self,
        config: VLLMConfig,
        num_engines: int = 2
    ):
        """
        初始化引擎池
        
        Args:
            config: vLLM 配置
            num_engines: 引擎数量
        """
        self.config = config
        self.num_engines = num_engines
        self.engines = []
        self._current_idx = 0
    
    def start(self):
        """启动所有引擎"""
        for i in range(self.num_engines):
            engine = VLLMEngine.remote(self.config)
            self.engines.append(engine)
        
        print(f"Started {self.num_engines} vLLM engines")
    
    def generate(self, prompts: List[str], **kwargs) -> List[str]:
        """
        使用轮询策略生成
        
        Args:
            prompts: 提示词列表
            **kwargs: 传递给 generate 的参数
            
        Returns:
            生成的响应
        """
        engine = self.engines[self._current_idx]
        self._current_idx = (self._current_idx + 1) % self.num_engines
        
        return ray.get(engine.generate.remote(prompts, **kwargs))
    
    def generate_parallel(self, prompts: List[str], **kwargs) -> List[str]:
        """
        并行生成 (拆分到多个引擎)
        
        Args:
            prompts: 提示词列表
            **kwargs: 传递给 generate 的参数
            
        Returns:
            生成的响应
        """
        # 拆分 prompts
        chunk_size = len(prompts) // self.num_engines + 1
        chunks = [prompts[i:i+chunk_size] 
                  for i in range(0, len(prompts), chunk_size)]
        
        # 并行调用
        futures = []
        for i, chunk in enumerate(chunks):
            if chunk:
                engine = self.engines[i % self.num_engines]
                futures.append(engine.generate.remote(chunk, **kwargs))
        
        # 收集结果
        results = []
        for future in futures:
            results.extend(ray.get(future))
        
        return results
    
    def shutdown(self):
        """关闭所有引擎"""
        for engine in self.engines:
            ray.kill(engine)
        self.engines = []
