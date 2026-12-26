import json
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

from flask import Flask, request, render_template_string

app = Flask(__name__)

# ========= 需要根据你的环境改的配置 =========
PROJECT_DIR = Path("/root/autodl-tmp/qgen")
MODEL_DIR = Path("/root/autodl-tmp/models/qwen/Qwen-7B-Chat")
LORA_DIR = PROJECT_DIR / "lora_ckpt" / "qwen7b_lora_bf16_v2_tuned"
PROMPT_MODULE = "structured_prompt"
PYTHON_BIN = "/root/autodl-tmp/conda_envs/qgen_old/bin/python"
RUN_SCRIPT = PROJECT_DIR / "run_ms.py"
OUTPUT_ROOT = PROJECT_DIR / "output" / "web_demo"
# =======================================

HTML_TEMPLATE = """
<!doctype html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <title>中文历史选择题生成演示</title>
    <style>
        body {
            font-family: Arial, "Microsoft YaHei", sans-serif;
            max-width: 900px;
            margin: 40px auto;
            padding: 0 20px;
            background: #f7f7f9;
            color: #222;
        }
        h1 {
            text-align: center;
        }
        .card {
            background: white;
            border-radius: 12px;
            padding: 24px;
            box-shadow: 0 2px 10px rgba(0,0,0,.06);
            margin-bottom: 20px;
        }
        textarea, input[type="text"] {
            width: 100%;
            padding: 12px;
            border: 1px solid #ccc;
            border-radius: 8px;
            font-size: 16px;
            box-sizing: border-box;
        }
        button {
            margin-top: 16px;
            padding: 10px 18px;
            border: none;
            border-radius: 8px;
            background: #2563eb;
            color: white;
            font-size: 16px;
            cursor: pointer;
        }
        button:hover {
            background: #1d4ed8;
        }
        .error {
            color: #b91c1c;
            white-space: pre-wrap;
        }
        .success {
            color: #166534;
        }
        .result-block {
            margin-top: 16px;
            padding: 16px;
            border-radius: 8px;
            background: #f8fafc;
            border: 1px solid #e5e7eb;
        }
        .option {
            margin: 6px 0;
        }
        .meta {
            font-size: 14px;
            color: #555;
        }
        .code {
            background: #111827;
            color: #e5e7eb;
            padding: 12px;
            border-radius: 8px;
            overflow-x: auto;
            white-space: pre-wrap;
        }
    </style>
</head>
<body>
    <h1>中文历史选择题生成演示</h1>

    <div class="card">
        <form method="post">
            <label for="kp"><strong>请输入历史知识点：</strong></label>
            <input type="text" id="kp" name="kp" value="{{ kp|default('') }}" placeholder="例如：洋务运动" required>
            <button type="submit">生成题目</button>
        </form>
    </div>

    {% if error %}
    <div class="card">
        <h3>运行错误</h3>
        <div class="error">{{ error }}</div>
    </div>
    {% endif %}

    {% if result %}
    <div class="card">
        <h3 class="success">生成成功</h3>
        <div class="meta">知识点：{{ result.knowledge_point }}</div>

        <div class="result-block">
            <p><strong>题目：</strong>{{ result.question }}</p>

            {% if result.options %}
                <div class="option"><strong>A.</strong> {{ result.options.get('A', '') }}</div>
                <div class="option"><strong>B.</strong> {{ result.options.get('B', '') }}</div>
                <div class="option"><strong>C.</strong> {{ result.options.get('C', '') }}</div>
                <div class="option"><strong>D.</strong> {{ result.options.get('D', '') }}</div>
            {% endif %}

            <p><strong>答案：</strong>{{ result.answer }}</p>

            {% if result.analysis %}
            <p><strong>解析：</strong>{{ result.analysis }}</p>
            {% endif %}
        </div>
    </div>
    {% endif %}

    {% if debug %}
    <div class="card">
        <h3>调试信息</h3>
        <div class="code">{{ debug }}</div>
    </div>
    {% endif %}
</body>
</html>
"""


def validate_paths():
    missing = []
    for p in [PROJECT_DIR, MODEL_DIR, LORA_DIR, RUN_SCRIPT]:
        if not Path(p).exists():
            missing.append(str(p))
    if not Path(PYTHON_BIN).exists():
        missing.append(PYTHON_BIN)
    return missing


def run_generation(knowledge_point: str):
    timestamp = str(int(time.time() * 1000))
    run_dir = OUTPUT_ROOT / timestamp
    run_dir.mkdir(parents=True, exist_ok=True)

    kp_file = run_dir / "demo_kp.txt"
    kp_file.write_text(knowledge_point.strip() + "\n", encoding="utf-8")

    cmd = [
        PYTHON_BIN,
        str(RUN_SCRIPT),
        "--model_dir", str(MODEL_DIR),
        "--lora_dir", str(LORA_DIR),
        "--points", str(kp_file),
        "--out_dir", str(run_dir),
        "--prompt_module", PROMPT_MODULE,
    ]

    proc = subprocess.run(
        cmd,
        cwd=str(PROJECT_DIR),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace"
    )

    debug_text = f"$ {' '.join(cmd)}\n\nSTDOUT:\n{proc.stdout}\n\nSTDERR:\n{proc.stderr}"

    if proc.returncode != 0:
        return None, debug_text, f"命令执行失败，返回码 {proc.returncode}"

    questions_file = run_dir / "questions.jsonl"
    if not questions_file.exists():
        return None, debug_text, f"未找到输出文件：{questions_file}"

    lines = [line.strip() for line in questions_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not lines:
        return None, debug_text, "questions.jsonl 为空，未生成有效结果"

    try:
        data = json.loads(lines[0])
    except Exception as e:
        return None, debug_text, f"输出 JSON 解析失败：{e}"

    # 兼容不同字段名
    result = {
        "knowledge_point": data.get("knowledge_point", knowledge_point),
        "question": data.get("question", ""),
        "options": data.get("options", {}),
        "answer": data.get("answer", ""),
        "analysis": data.get("analysis", data.get("explanation", "")),
    }
    return result, debug_text, None


@app.route("/", methods=["GET", "POST"])
def index():
    kp = ""
    result = None
    error = None
    debug = None

    missing = validate_paths()
    if missing:
        return render_template_string(
            HTML_TEMPLATE,
            kp=kp,
            result=None,
            error="以下路径不存在，请先检查配置：\n" + "\n".join(missing),
            debug=None
        )

    if request.method == "POST":
        kp = request.form.get("kp", "").strip()
        if not kp:
            error = "知识点不能为空"
        else:
            result, debug, error = run_generation(kp)

    return render_template_string(
        HTML_TEMPLATE,
        kp=kp,
        result=result,
        error=error,
        debug=debug
    )


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=7860, debug=False)