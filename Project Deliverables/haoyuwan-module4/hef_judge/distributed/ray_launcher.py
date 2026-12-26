"""
Ray 分布式训练启动器

使用 Ray Train 进行分布式训练调度。
"""

import os
from dataclasses import dataclass
from typing import Optional, Callable, Any
from pathlib import Path


@dataclass
class RayConfig:
    """Ray 配置"""
    # 集群配置
    address: str = "auto"  # "auto" 或 "local" 或 "ray://..."
    num_workers: int = 1
    use_gpu: bool = True
    resources_per_worker: dict = None
    
    # 存储配置
    storage_path: str = "./ray_results"
    experiment_name: str = "hef_judge_training"
    
    # 容错配置
    max_failures: int = 3
    checkpoint_frequency: int = 10
    
    def __post_init__(self):
        if self.resources_per_worker is None:
            self.resources_per_worker = {"GPU": 1, "CPU": 8}


class RayLauncher:
    """
    Ray 分布式启动器
    
    封装 Ray Train 用于分布式训练。
    """
    
    def __init__(self, config: Optional[RayConfig] = None):
        """
        初始化启动器
        
        Args:
            config: Ray 配置
        """
        self.config = config or RayConfig()
        self._initialized = False
    
    def init(self):
        """初始化 Ray 集群"""
        if self._initialized:
            return
        
        import ray
        
        if self.config.address == "local":
            ray.init(ignore_reinit_error=True)
        else:
            ray.init(address=self.config.address, ignore_reinit_error=True)
        
        self._initialized = True
        print(f"Ray initialized: {ray.cluster_resources()}")
    
    def shutdown(self):
        """关闭 Ray"""
        import ray
        if self._initialized:
            ray.shutdown()
            self._initialized = False
    
    def launch_training(
        self,
        train_func: Callable,
        train_config: dict,
        num_workers: Optional[int] = None,
        use_gpu: Optional[bool] = None
    ) -> Any:
        """
        启动分布式训练
        
        Args:
            train_func: 训练函数
            train_config: 训练配置
            num_workers: 工作进程数
            use_gpu: 是否使用 GPU
            
        Returns:
            训练结果
        """
        from ray.train.torch import TorchTrainer
        from ray.train import ScalingConfig, RunConfig, CheckpointConfig
        
        self.init()
        
        # 配置
        num_workers = num_workers or self.config.num_workers
        use_gpu = use_gpu if use_gpu is not None else self.config.use_gpu
        
        scaling_config = ScalingConfig(
            num_workers=num_workers,
            use_gpu=use_gpu,
            resources_per_worker=self.config.resources_per_worker
        )
        
        run_config = RunConfig(
            name=self.config.experiment_name,
            storage_path=self.config.storage_path,
            checkpoint_config=CheckpointConfig(
                num_to_keep=3,
                checkpoint_frequency=self.config.checkpoint_frequency
            ),
            failure_config=ray.train.FailureConfig(
                max_failures=self.config.max_failures
            )
        )
        
        # 创建训练器
        trainer = TorchTrainer(
            train_loop_per_worker=train_func,
            train_loop_config=train_config,
            scaling_config=scaling_config,
            run_config=run_config
        )
        
        # 执行训练
        result = trainer.fit()
        
        return result
    
    def launch_inference_service(
        self,
        model_path: str,
        num_replicas: int = 1,
        route_prefix: str = "/judge"
    ):
        """
        启动推理服务
        
        Args:
            model_path: 模型路径
            num_replicas: 副本数
            route_prefix: 路由前缀
        """
        from ray import serve
        from .reward_server import RewardServer
        
        self.init()
        
        # 部署服务
        serve.start()
        
        deployment = serve.deployment(
            RewardServer,
            name="judge_service",
            num_replicas=num_replicas,
            ray_actor_options={"num_gpus": 1}
        )
        
        deployment.bind(model_path).deploy()
        
        print(f"Judge service deployed at: http://localhost:8000{route_prefix}")
    
    @staticmethod
    def create_placement_group(bundles: list[dict], strategy: str = "SPREAD"):
        """
        创建放置组
        
        Args:
            bundles: 资源束 [{"GPU": 1}, {"GPU": 1}]
            strategy: 放置策略 SPREAD/PACK/STRICT_SPREAD/STRICT_PACK
            
        Returns:
            PlacementGroup
        """
        import ray
        from ray.util.placement_group import placement_group
        
        pg = placement_group(bundles, strategy=strategy)
        ray.get(pg.ready())
        
        return pg


def example_train_loop(config: dict):
    """示例训练循环"""
    import ray.train as train
    import torch
    
    # 获取分布式信息
    world_size = train.get_context().get_world_size()
    rank = train.get_context().get_world_rank()
    
    print(f"Worker {rank}/{world_size} starting...")
    
    # 模拟训练
    for epoch in range(config.get("epochs", 3)):
        loss = torch.rand(1).item()
        
        # 报告指标
        train.report({"loss": loss, "epoch": epoch})
        
        # 保存检查点
        if epoch % 5 == 0:
            train.report(
                {"loss": loss, "epoch": epoch},
                checkpoint=train.Checkpoint.from_directory("./checkpoint")
            )
    
    print(f"Worker {rank} finished!")
