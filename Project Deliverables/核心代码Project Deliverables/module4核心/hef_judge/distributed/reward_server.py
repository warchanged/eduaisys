"""
奖励服务器

基于 Ray Serve + FastAPI 的在线奖励计算服务。
用于 RLHF 训练中的实时奖励计算。
"""

import ray
from ray import serve
from fastapi import FastAPI
from pydantic import BaseModel
from typing import List, Optional


# FastAPI 应用
app = FastAPI(title="HEF-J Reward Server")


class ScoreRequest(BaseModel):
    """评分请求"""
    prompt: str
    response: str
    include_uncertainty: bool = True


class ScoreResponse(BaseModel):
    """评分响应"""
    score: float
    ppl: Optional[float] = None
    entropy: Optional[float] = None
    gate_passed: bool = True
    confidence: float = 1.0


class BatchScoreRequest(BaseModel):
    """批量评分请求"""
    prompts: List[str]
    responses: List[str]
    include_uncertainty: bool = True


class BatchScoreResponse(BaseModel):
    """批量评分响应"""
    scores: List[ScoreResponse]


@serve.deployment(
    ray_actor_options={"num_gpus": 1},
    max_ongoing_requests=100
)
@serve.ingress(app)
class RewardServer:
    """
    奖励服务器 (Ray Serve Deployment)
    
    提供在线奖励计算 API。
    """
    
    def __init__(self, model_path: str):
        """
        初始化奖励服务器
        
        Args:
            model_path: 裁判模型路径
        """
        import sys
        sys.path.insert(0, str(__file__).rsplit('distributed', 1)[0])
        
        from hef_judge.scorer.hybrid_scorer import HybridScorer, ScorerConfig
        
        config = ScorerConfig(
            judge_model_path=model_path,
            prob_model_path=model_path,
            device="cuda"
        )
        
        self.scorer = HybridScorer.from_pretrained(model_path, config=config)
        print(f"RewardServer initialized with model: {model_path}")
    
    @app.post("/score", response_model=ScoreResponse)
    async def score(self, request: ScoreRequest) -> ScoreResponse:
        """
        单个评分
        
        Args:
            request: 评分请求
            
        Returns:
            评分响应
        """
        result = self.scorer.score(
            prompt=request.prompt,
            response=request.response,
            skip_uncertainty=not request.include_uncertainty
        )
        
        return ScoreResponse(
            score=result.final_score,
            ppl=result.ppl if request.include_uncertainty else None,
            entropy=result.entropy if request.include_uncertainty else None,
            gate_passed=result.gate_passed,
            confidence=result.confidence
        )
    
    @app.post("/batch_score", response_model=BatchScoreResponse)
    async def batch_score(self, request: BatchScoreRequest) -> BatchScoreResponse:
        """
        批量评分
        
        Args:
            request: 批量评分请求
            
        Returns:
            批量评分响应
        """
        results = self.scorer.score_batch(
            prompts=request.prompts,
            responses=request.responses
        )
        
        scores = []
        for result in results:
            scores.append(ScoreResponse(
                score=result.final_score,
                ppl=result.ppl if request.include_uncertainty else None,
                entropy=result.entropy if request.include_uncertainty else None,
                gate_passed=result.gate_passed,
                confidence=result.confidence
            ))
        
        return BatchScoreResponse(scores=scores)
    
    @app.get("/health")
    async def health(self):
        """健康检查"""
        return {"status": "healthy"}
    
    @app.post("/calibrate")
    async def calibrate(
        self,
        entropy_threshold: float,
        ppl_threshold: float
    ):
        """
        更新阈值
        
        Args:
            entropy_threshold: 新的熵阈值
            ppl_threshold: 新的 PPL 阈值
        """
        self.scorer.calibrate_thresholds(entropy_threshold, ppl_threshold)
        return {
            "status": "updated",
            "entropy_threshold": entropy_threshold,
            "ppl_threshold": ppl_threshold
        }


def deploy_reward_server(
    model_path: str,
    num_replicas: int = 1,
    host: str = "0.0.0.0",
    port: int = 8000
):
    """
    部署奖励服务器
    
    Args:
        model_path: 模型路径
        num_replicas: 副本数
        host: 主机地址
        port: 端口
    """
    ray.init(ignore_reinit_error=True)
    serve.start(http_options={"host": host, "port": port})
    
    # 部署
    deployment = RewardServer.bind(model_path)
    serve.run(deployment)
    
    print(f"Reward server deployed at http://{host}:{port}")
    print("Endpoints:")
    print("  POST /score - Single score")
    print("  POST /batch_score - Batch score")
    print("  GET /health - Health check")
    print("  POST /calibrate - Update thresholds")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--num_replicas", type=int, default=1)
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    
    deploy_reward_server(
        model_path=args.model_path,
        num_replicas=args.num_replicas,
        host=args.host,
        port=args.port
    )
