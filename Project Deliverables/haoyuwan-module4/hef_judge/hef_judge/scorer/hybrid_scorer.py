"""
混合打分器 (Hybrid Scorer)

整合 PPL 计算、Entropy 计算、裁判模型和门控融合的主类。
"""

import torch
from typing import Any, Optional, Union, TYPE_CHECKING
from dataclasses import dataclass

if TYPE_CHECKING:  # pragma: no cover - typing only
    from transformers import AutoModelForCausalLM, AutoTokenizer

from .gated_fusion import GatedFusion, FusionConfig, FusionResult
from ..judge import HEFJudge, JudgeConfig


@dataclass
class ScorerConfig:
    """混合打分器配置"""
    # 模型路径
    judge_model_path: str = ""
    prob_model_path: str = ""  # 用于计算 PPL/Entropy 的模型
    
    # 融合配置
    fusion_config: Optional[FusionConfig] = None
    
    # 推理配置
    device: str = "cuda"
    torch_dtype: str = "bfloat16"
    max_new_tokens: int = 512
    temperature: float = 0.0  # 贪婪解码
    
    # 快速拒绝
    fast_reject_enabled: bool = True
    fast_reject_ppl_threshold: float = 100.0  # 超过此值直接拒绝

    # 裁判调用 rubric（默认用于 _call_judge）
    default_rubric: str = (
        "Score 1: Very poor. Score 2: Poor. Score 3: Acceptable. "
        "Score 4: Good. Score 5: Excellent."
    )


@dataclass  
class HybridScore:
    """混合打分结果"""
    final_score: float
    judge_score: float
    ppl: float
    entropy: float
    gate_passed: bool
    confidence: float
    fast_rejected: bool = False
    reasoning: str = ""


class HybridScorer:
    """
    混合熵过滤打分器
    
    核心流程:
    1. 计算 PPL 和 Entropy
    2. 快速拒绝检查 (可选)
    3. 调用裁判模型
    4. 门控融合
    """
    
    def __init__(
        self,
        judge_model: Optional[Any] = None,
        prob_model: Optional[Any] = None,
        tokenizer: Optional[Any] = None,
        config: Optional[ScorerConfig] = None,
        judge: Optional["HEFJudge"] = None,
    ):
        """
        初始化混合打分器
        
        Args:
            judge_model: 裁判模型 (可后续加载)
            prob_model: 概率模型 (用于 PPL/Entropy)
            tokenizer: 分词器
            config: 配置
            judge: 直接注入 HEFJudge 实例，用于 _call_judge；
                   若未提供但给了 judge_model + tokenizer，会自动构造
        """
        self.config = config or ScorerConfig()
        self.tokenizer = tokenizer
        
        # 初始化组件
        self.ppl_calc = None
        self.entropy_calc = None
        self.gate = GatedFusion(self.config.fusion_config)
        
        # 加载模型 - 按需导入避免强依赖 transformers
        if prob_model is not None and tokenizer is not None:
            from .ppl_calculator import PPLCalculator
            from .entropy_calculator import EntropyCalculator
            self.ppl_calc = PPLCalculator(prob_model, tokenizer, self.config.device)
            self.entropy_calc = EntropyCalculator(prob_model, tokenizer, self.config.device)
        
        self.judge_model = judge_model

        if judge is not None:
            self.judge = judge
        elif judge_model is not None and tokenizer is not None:
            judge_cfg = JudgeConfig(
                device=self.config.device,
                torch_dtype=self.config.torch_dtype,
                max_new_tokens=self.config.max_new_tokens,
                temperature=self.config.temperature,
                do_sample=self.config.temperature > 0.0,
            )
            self.judge = HEFJudge(model=judge_model, tokenizer=tokenizer, config=judge_cfg)
        else:
            self.judge = None
    
    @classmethod
    def from_pretrained(
        cls,
        model_path: str,
        judge_model_path: Optional[str] = None,
        config: Optional[ScorerConfig] = None
    ) -> "HybridScorer":
        """
        从预训练模型加载
        
        Args:
            model_path: 概率模型路径
            judge_model_path: 裁判模型路径 (可选，默认同 model_path)
            config: 配置
            
        Returns:
            HybridScorer 实例
        """
        from transformers import AutoModelForCausalLM, AutoTokenizer

        config = config or ScorerConfig()
        
        # 确定数据类型
        dtype_map = {
            "bfloat16": torch.bfloat16,
            "float16": torch.float16,
            "float32": torch.float32
        }
        torch_dtype = dtype_map.get(config.torch_dtype, torch.bfloat16)
        
        # 加载分词器
        tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        
        # 加载概率模型
        prob_model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch_dtype,
            device_map=config.device,
            trust_remote_code=True
        )
        
        # 加载裁判模型
        judge_path = judge_model_path or model_path
        if judge_path != model_path:
            judge_model = AutoModelForCausalLM.from_pretrained(
                judge_path,
                torch_dtype=torch_dtype,
                device_map=config.device,
                trust_remote_code=True
            )
        else:
            judge_model = prob_model  # 共享模型
        
        return cls(
            judge_model=judge_model,
            prob_model=prob_model,
            tokenizer=tokenizer,
            config=config
        )
    
    def _fast_reject(self, ppl: float) -> bool:
        """
        快速拒绝检查
        
        如果 PPL 过高，直接拒绝，不调用裁判模型
        
        Args:
            ppl: 困惑度
            
        Returns:
            bool: 是否应该拒绝
        """
        if not self.config.fast_reject_enabled:
            return False
        return ppl > self.config.fast_reject_ppl_threshold
    
    def _call_judge(self, prompt: str, response: str) -> tuple[float, str]:
        """
        调用裁判模型进行评分
        
        若注入了 HEFJudge 实例，会走 absolute_grade()。
        否则（例如单元测试时未注入裁判），返回中间分作为降级。
        
        Args:
            prompt: 提示词
            response: 待评估回复
            
        Returns:
            score: 分数 (1-5)
            reasoning: 推理过程
        """
        if self.judge is None:
            return 3.0, "No judge attached (fallback neutral score)"

        result = self.judge.absolute_grade(
            instruction=prompt,
            response=response,
            reference_answer="",
            rubric=self.config.default_rubric,
        )
        return float(result.score), result.feedback

    @staticmethod
    def _as_float(value: Union[float, tuple]) -> float:
        """
        PPLCalculator.compute() 和 EntropyCalculator.compute() 在
        return_token_level=True 时返回 (float, list[float])；
        规整为单一 float 防止调用方误把 tuple 传给 fusion。
        """
        if isinstance(value, tuple):
            return float(value[0])
        return float(value)
    
    @torch.no_grad()
    def score(
        self,
        prompt: str,
        response: str,
        skip_uncertainty: bool = False
    ) -> HybridScore:
        """
        对单个回复进行混合打分
        
        Args:
            prompt: 输入提示词
            response: 模型生成的回复
            skip_uncertainty: 是否跳过不确定性计算 (仅用裁判)
            
        Returns:
            HybridScore: 混合打分结果
        """
        # Step 1: 计算不确定性指标
        if not skip_uncertainty and self.ppl_calc is not None:
            ppl = self._as_float(self.ppl_calc.compute(prompt, response))
            entropy = self._as_float(self.entropy_calc.compute(prompt, response))
        else:
            ppl = 0.0
            entropy = 0.0
        
        # Step 2: 快速拒绝检查
        if self._fast_reject(ppl):
            return HybridScore(
                final_score=self.gate.config.penalty_score,
                judge_score=0.0,
                ppl=ppl,
                entropy=entropy,
                gate_passed=False,
                confidence=0.0,
                fast_rejected=True,
                reasoning="Fast rejected due to high PPL"
            )
        
        # Step 3: 调用裁判模型
        judge_score, reasoning = self._call_judge(prompt, response)
        
        # Step 4: 门控融合
        if skip_uncertainty:
            return HybridScore(
                final_score=judge_score,
                judge_score=judge_score,
                ppl=ppl,
                entropy=entropy,
                gate_passed=True,
                confidence=1.0,
                reasoning=reasoning
            )
        
        fusion_result = self.gate.fuse(judge_score, ppl, entropy)
        
        return HybridScore(
            final_score=fusion_result.hybrid_score,
            judge_score=judge_score,
            ppl=ppl,
            entropy=entropy,
            gate_passed=fusion_result.gate_value == 1,
            confidence=fusion_result.confidence,
            reasoning=reasoning
        )
    
    def score_batch(
        self,
        prompts: list[str],
        responses: list[str]
    ) -> list[HybridScore]:
        """
        批量打分
        
        Args:
            prompts: 提示词列表
            responses: 回复列表
            
        Returns:
            scores: 混合打分结果列表
        """
        return [
            self.score(p, r) 
            for p, r in zip(prompts, responses)
        ]
    
    def calibrate_thresholds(
        self,
        entropy_threshold: float,
        ppl_threshold: float
    ):
        """
        校准阈值
        
        Args:
            entropy_threshold: 熵阈值
            ppl_threshold: PPL 阈值
        """
        self.gate.update_thresholds(entropy_threshold, ppl_threshold)
