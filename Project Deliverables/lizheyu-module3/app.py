import os
import uuid
import shutil
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import uvicorn

# 导入刚才编写的业务逻辑类
from service import TableMathSolverService

app = FastAPI(title="带表格数学题 AI 解答模型 API")

# 配置跨域（方便前端调用）
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# 全局变量存储服务实例
solver = None


@app.on_event("startup")
async def startup_event():
    """服务器启动时加载模型，避免每次请求重复加载"""
    global solver
    try:
        # 初始化服务，确保路径指向正确的模型和词表文件
        solver = TableMathSolverService(
            model_dir="models/",
            lang_path="langs.pkl",
            bert_path="./chinese-bert-wwm-ext"
        )
        print("模型加载成功，服务就绪！")
    except Exception as e:
        print(f"模型加载失败: {e}")
        # 在生产环境下建议抛出异常阻止启动
        raise e


@app.post("/api/v1/solve")
async def solve_math_problem(file: UploadFile = File(...)):
    """
    上传图片并获取解答结果
    """
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="请上传有效的图片文件")

    # 创建临时文件路径
    temp_dir = "temp_uploads"
    os.makedirs(temp_dir, exist_ok=True)
    file_extension = os.path.splitext(file.filename)[1]
    temp_filename = f"{uuid.uuid4()}{file_extension}"
    temp_path = os.path.join(temp_dir, temp_filename)

    try:
        # 保存上传的文件到磁盘
        with open(temp_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        # 调用推理流水线
        # Step 1-6 都在 solve 方法内部完成
        result = solver.solve(temp_path)

        return {
            "status": "success",
            "filename": file.filename,
            "data": result
        }

    except Exception as e:
        return {
            "status": "error",
            "message": str(e)
        }

    finally:
        # 处理完毕后删除临时图片，释放空间
        if os.path.exists(temp_path):
            os.remove(temp_path)


@app.get("/health")
async def health_check():
    """健康检查接口"""
    return {"status": "healthy", "model_loaded": solver is not None}


if __name__ == "__main__":
    # 启动命令：python app.py
    uvicorn.run(app, host="0.0.0.0", port=8000)