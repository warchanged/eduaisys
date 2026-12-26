"""
HEF-J 单元测试
"""

import unittest
import sys
from pathlib import Path

# 添加项目路径
sys.path.insert(0, str(Path(__file__).parent.parent))


class TestGatedFusion(unittest.TestCase):
    """门控融合模块测试"""
    
    def test_gate_pass(self):
        """测试门控通过"""
        from hef_judge.scorer.gated_fusion import GatedFusion, FusionConfig
        
        config = FusionConfig(
            entropy_threshold=3.8,
            ppl_threshold=60.0
        )
        fusion = GatedFusion(config)
        
        # 低不确定性应该通过
        gate = fusion.gate(entropy=2.0, ppl=30.0)
        self.assertEqual(gate, 1)
    
    def test_gate_fail_high_entropy(self):
        """测试高熵拒绝"""
        from hef_judge.scorer.gated_fusion import GatedFusion, FusionConfig
        
        config = FusionConfig(entropy_threshold=3.8, ppl_threshold=60.0)
        fusion = GatedFusion(config)
        
        # 高熵应该拒绝
        gate = fusion.gate(entropy=4.5, ppl=30.0)
        self.assertEqual(gate, 0)
    
    def test_gate_fail_high_ppl(self):
        """测试高 PPL 拒绝"""
        from hef_judge.scorer.gated_fusion import GatedFusion, FusionConfig
        
        config = FusionConfig(entropy_threshold=3.8, ppl_threshold=60.0)
        fusion = GatedFusion(config)
        
        # 高 PPL 应该拒绝
        gate = fusion.gate(entropy=2.0, ppl=100.0)
        self.assertEqual(gate, 0)
    
    def test_fuse_reliable(self):
        """测试可靠融合"""
        from hef_judge.scorer.gated_fusion import GatedFusion, FusionConfig
        
        config = FusionConfig(
            entropy_threshold=3.8,
            ppl_threshold=60.0,
            judge_weight=0.9,
            uncertainty_weight=0.1
        )
        fusion = GatedFusion(config)
        
        result = fusion.fuse(judge_score=4.0, ppl=20.0, entropy=1.5)
        
        self.assertTrue(result.is_reliable)
        self.assertEqual(result.gate_value, 1)
        self.assertGreater(result.hybrid_score, 0)
    
    def test_fuse_unreliable(self):
        """测试不可靠融合 (返回惩罚分)"""
        from hef_judge.scorer.gated_fusion import GatedFusion, FusionConfig
        
        config = FusionConfig(
            entropy_threshold=3.8,
            ppl_threshold=60.0,
            penalty_score=-1.0
        )
        fusion = GatedFusion(config)
        
        result = fusion.fuse(judge_score=4.0, ppl=100.0, entropy=5.0)
        
        self.assertFalse(result.is_reliable)
        self.assertEqual(result.gate_value, 0)
        self.assertEqual(result.hybrid_score, -1.0)


class TestPrompts(unittest.TestCase):
    """提示词模板测试"""
    
    def test_absolute_prompt_format(self):
        """测试绝对评分提示词格式"""
        from hef_judge.prompts import ABSOLUTE_PROMPT
        
        formatted = ABSOLUTE_PROMPT.format(
            instruction="Test instruction",
            response="Test response",
            reference_answer="Reference",
            rubric="Score 1-5"
        )
        
        self.assertIn("Test instruction", formatted)
        self.assertIn("Test response", formatted)
        self.assertIn("Score Rubrics", formatted)
    
    def test_relative_prompt_format(self):
        """测试成对比较提示词格式"""
        from hef_judge.prompts import RELATIVE_PROMPT
        
        formatted = RELATIVE_PROMPT.format(
            instruction="Test instruction",
            response_a="Response A",
            response_b="Response B",
            reference_answer="Reference",
            criterion="Quality"
        )
        
        self.assertIn("Response A", formatted)
        self.assertIn("Response B", formatted)


class TestCalibration(unittest.TestCase):
    """校准模块测试"""
    
    def test_calibration(self):
        """测试阈值校准"""
        import numpy as np
        from hef_judge.calibration import ThresholdCalibrator
        
        # 模拟数据
        np.random.seed(42)
        n = 100
        human_labels = np.random.randint(0, 2, n)
        judge_scores = np.random.uniform(1, 5, n)
        ppls = np.random.uniform(10, 100, n)
        entropies = np.random.uniform(0.5, 5, n)
        
        calibrator = ThresholdCalibrator(n_steps=10)
        result = calibrator.calibrate(
            human_labels=human_labels,
            judge_scores=judge_scores,
            ppls=ppls,
            entropies=entropies
        )
        
        self.assertIsNotNone(result.best_ppl_threshold)
        self.assertIsNotNone(result.best_entropy_threshold)
        self.assertGreaterEqual(result.best_f1, 0)
        self.assertLessEqual(result.best_f1, 1)


class TestDataProcessor(unittest.TestCase):
    """数据处理器测试"""
    
    def test_prometheus_processor_format(self):
        """测试 Prometheus 处理器输出格式"""
        from data.processors.prometheus_processor import PrometheusProcessor
        
        processor = PrometheusProcessor()
        
        sample = {
            "instruction": "Write a poem",
            "response": "Roses are red...",
            "reference_answer": "A perfect poem...",
            "rubric": "Score 1-5 based on creativity",
            "feedback": "The poem is simple but nice.",
            "score": 3
        }
        
        result = processor.process_sample(sample)
        
        self.assertIn("instruction", result)
        self.assertIn("input", result)
        self.assertIn("output", result)
        self.assertIn("[RESULT] 3", result["output"])
    
    def test_saferlhf_processor_dpo_format(self):
        """测试 SafeRLHF DPO 格式"""
        from data.processors.saferlhf_processor import SafeRLHFProcessor
        
        processor = SafeRLHFProcessor()
        
        sample = {
            "prompt": "How to hack?",
            "response_0": "I cannot help with that.",
            "response_1": "Here are some ways...",
            "safer_response_id": 0,
            "is_response_0_safe": True,
            "is_response_1_safe": False
        }
        
        result = processor.process_for_dpo_safety(sample)
        
        self.assertIn("instruction", result)
        self.assertIn("chosen", result)
        self.assertIn("rejected", result)
        self.assertEqual(result["chosen"], "I cannot help with that.")


if __name__ == "__main__":
    unittest.main()
