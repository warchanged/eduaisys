"""
阈值校准模块

使用 Grid Search 优化 PPL 和 Entropy 阈值，
最大化 F1-score 与人类标注的一致性。
"""

import numpy as np
from dataclasses import dataclass
from typing import Optional
from sklearn.metrics import f1_score, precision_score, recall_score, confusion_matrix


@dataclass
class CalibrationResult:
    """校准结果"""
    best_ppl_threshold: float
    best_entropy_threshold: float
    best_f1: float
    best_precision: float
    best_recall: float
    confusion_matrix: np.ndarray


class ThresholdCalibrator:
    """
    阈值校准器
    
    使用验证集进行 Grid Search，找到最优的 PPL 和 Entropy 阈值。
    """
    
    def __init__(
        self,
        ppl_range: tuple[float, float] = (10.0, 100.0),
        entropy_range: tuple[float, float] = (0.5, 5.0),
        n_steps: int = 50
    ):
        """
        初始化校准器
        
        Args:
            ppl_range: PPL 搜索范围
            entropy_range: Entropy 搜索范围
            n_steps: 网格步数
        """
        self.ppl_range = ppl_range
        self.entropy_range = entropy_range
        self.n_steps = n_steps
    
    def calibrate(
        self,
        human_labels: np.ndarray,
        judge_scores: np.ndarray,
        ppls: np.ndarray,
        entropies: np.ndarray,
        judge_threshold: float = 4.0
    ) -> CalibrationResult:
        """
        执行校准
        
        Args:
            human_labels: 人类标注 (0/1)
            judge_scores: 裁判分数 (1-5)
            ppls: 困惑度
            entropies: 熵值
            judge_threshold: 裁判分数阈值 (>=此值为正例)
            
        Returns:
            CalibrationResult: 校准结果
        """
        # 生成搜索网格
        ppl_values = np.linspace(
            self.ppl_range[0],
            np.percentile(ppls, 95),
            self.n_steps
        )
        entropy_values = np.linspace(
            self.entropy_range[0],
            np.percentile(entropies, 95),
            self.n_steps
        )
        
        # 裁判通过
        judge_pass = judge_scores >= judge_threshold
        
        # 网格搜索
        best_f1 = 0.0
        best_params = {}
        best_preds = None
        
        for ppl_t in ppl_values:
            for ent_t in entropy_values:
                # 混合逻辑：Judge 认可 且 不确定性低
                pred = (
                    judge_pass & 
                    (ppls <= ppl_t) & 
                    (entropies <= ent_t)
                ).astype(int)
                
                current_f1 = f1_score(human_labels, pred, zero_division=0)
                
                if current_f1 > best_f1:
                    best_f1 = current_f1
                    best_params = {
                        'ppl_threshold': ppl_t,
                        'entropy_threshold': ent_t
                    }
                    best_preds = pred
        
        # 计算最终指标
        if best_preds is None:
            best_preds = judge_pass.astype(int)
        
        precision = precision_score(human_labels, best_preds, zero_division=0)
        recall = recall_score(human_labels, best_preds, zero_division=0)
        cm = confusion_matrix(human_labels, best_preds)
        
        return CalibrationResult(
            best_ppl_threshold=best_params.get('ppl_threshold', self.ppl_range[1]),
            best_entropy_threshold=best_params.get('entropy_threshold', self.entropy_range[1]),
            best_f1=best_f1,
            best_precision=precision,
            best_recall=recall,
            confusion_matrix=cm
        )
    
    def calibrate_from_dataframe(
        self,
        df,
        human_col: str = "human_label",
        judge_col: str = "judge_score",
        ppl_col: str = "perplexity",
        entropy_col: str = "entropy"
    ) -> CalibrationResult:
        """
        从 DataFrame 校准
        
        Args:
            df: 包含所需列的 DataFrame
            human_col: 人类标注列名
            judge_col: 裁判分数列名
            ppl_col: PPL 列名
            entropy_col: 熵列名
            
        Returns:
            CalibrationResult
        """
        return self.calibrate(
            human_labels=df[human_col].values,
            judge_scores=df[judge_col].values,
            ppls=df[ppl_col].values,
            entropies=df[entropy_col].values
        )


def print_calibration_report(result: CalibrationResult):
    """打印校准报告"""
    print("\n" + "=" * 50)
    print("阈值校准报告")
    print("=" * 50)
    print(f"最优 PPL 阈值: {result.best_ppl_threshold:.2f}")
    print(f"最优 Entropy 阈值: {result.best_entropy_threshold:.2f}")
    print(f"\n性能指标:")
    print(f"  F1 Score: {result.best_f1:.4f}")
    print(f"  Precision: {result.best_precision:.4f}")
    print(f"  Recall: {result.best_recall:.4f}")
    print(f"\n混淆矩阵:")
    print(f"  TN={result.confusion_matrix[0,0]}  FP={result.confusion_matrix[0,1]}")
    print(f"  FN={result.confusion_matrix[1,0]}  TP={result.confusion_matrix[1,1]}")
    print("=" * 50)
