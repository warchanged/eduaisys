import torch
import torch.nn as nn
from bs4 import BeautifulSoup
from transformers import AutoModel, AutoTokenizer, BertTokenizer
import pickle
import os
import re
from paddleocr import PaddleOCR# 引入 paddleocr
import numpy as np
import time

# 导入你原项目中的核心模型定义
from models import EncoderSeq, Prediction, GenerateNode, Merge
# from ocr_api import KimiOCR
from pre_data import transfer_num_1, get_relation_matrix
from expressions_transfer import compute_prefix_expression, out_expression_list, prefix_to_infix


class TableMathSolverService:
    def __init__(self, model_dir="models/", lang_path="langs.pkl", bert_path="./chinese-bert-wwm-ext",
                 device="cpu"):
        """
        初始化全流程推理服务

        """
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")

        # 1. 初始化 OCR 模块
        print("正在加载 OCR 模型...")
        # self.ocr_tokenizer = AutoTokenizer.from_pretrained("stepfun-ai/GOT-OCR2_0", trust_remote_code=True)
        # self.ocr_model = AutoModel.from_pretrained(
        #     "stepfun-ai/GOT-OCR2_0",
        #     trust_remote_code=True,
        #     torch_dtype=torch.float16,
        #     low_cpu_mem_usage=True
        # ).to(self.device).eval()
        # self.ocr_engine = KimiOCR(os.getenv("KIMI_API_KEY", ""))
        self.ocr_engine = PaddleOCR(use_angle_cls=True, lang="ch")

        # 2. 加载解答模型词表 (Lang对象)
        print("正在加载词表...")
        with open(lang_path, 'rb') as f:
            # 包含 input_lang, output_lang, generate_nums, copy_nums
            self.input_lang, self.output_lang, self.generate_nums, self.copy_nums = pickle.load(f)

        self.generate_num_ids = [self.output_lang.word2index[num] for num in self.generate_nums]
        self.bert_tokenizer = BertTokenizer.from_pretrained(bert_path)

        # 3. 初始化解答模型架构
        print("正在加载解答模型权重...")
        hidden_size = 768
        embedding_size = 128
        op_nums = self.output_lang.n_words - self.copy_nums - 1 - len(self.generate_nums)

        self.encoder = EncoderSeq(input_size=self.input_lang.n_words, embedding_size=embedding_size,
                                  hidden_size=hidden_size).to(self.device)
        self.predict = Prediction(hidden_size=hidden_size, op_nums=op_nums, input_size=len(self.generate_nums)).to(
            self.device)
        self.generate = GenerateNode(hidden_size=hidden_size, op_nums=op_nums, embedding_size=embedding_size).to(
            self.device)
        self.merge = Merge(hidden_size=hidden_size, embedding_size=embedding_size).to(self.device)

        # 载入训练好的权重
        self.encoder.load_state_dict(torch.load(os.path.join(model_dir, "encoder_"), map_location=self.device),
                                     strict=False)
        self.predict.load_state_dict(torch.load(os.path.join(model_dir, "predict_"), map_location=self.device))
        self.generate.load_state_dict(torch.load(os.path.join(model_dir, "generate_"), map_location=self.device))
        self.merge.load_state_dict(torch.load(os.path.join(model_dir, "merge_"), map_location=self.device))

        for m in [self.encoder, self.predict, self.generate, self.merge]:
            m.eval()

    def _parse_latex_to_json(self, raw_output):
        """
            解析 GOT-OCR 的 Raw Output 字符串为指定的 JSON 格式。
            """

        # --- 内部辅助函数 ---
        def clean_latex_math(text):
            """
            去除 \( 和 \)，处理分数中的空格 (如 '7 / 8' -> '7/8')
            """
            if not text:
                return ""
            # 1. 去除 LaTeX 数学公式标记 \( 和 \)
            text = text.replace(r'\(', '').replace(r'\)', '')
            # 2. 去除分数斜杠两侧的空格 (根据您的示例 7/8 紧凑格式)
            text = text.replace(' / ', '/')
            # 3. 去除首尾空白
            return text.strip()

        def parse_value(val):
            """尝试将字符串转换为数字，如果失败则返回原字符串"""
            try:
                return int(val)
            except ValueError:
                return val

        # --- 1. 分离表格块和文本块 ---
        # 查找 \begin{tabular} 开始 和 \end{tabular} 结束的位置
        tabular_start_match = re.search(r'\\begin{tabular}\{.*?\}', raw_output, re.DOTALL)
        tabular_end_match = re.search(r'\\end{tabular}', raw_output)

        if not tabular_start_match or not tabular_end_match:
            return {"error": "未在输入中找到 LaTeX 表格"}

        # 提取表格部分（包含 \begin 和 \end）
        table_block_start = tabular_start_match.start()
        table_block_end = tabular_end_match.end()
        table_raw = raw_output[table_block_start:table_block_end]

        # 提取问题文本（表格之后的部分）
        problem_text_raw = raw_output[table_block_end:].strip()

        # 清洗问题文本
        # 针对文本中的公式（如 (1/3)）也进行清理，并尝试去除公式周围可能的多余空格
        # 这里主要去除 \( \) 和 / 两侧空格
        problem_text = clean_latex_math(problem_text_raw)
        # 额外处理：如果文本中公式周围有明显多余空格（取决于OCR结果），可以使用正则进一步优化
        # 简单处理：将 " ( " 变成 "(" 等（可选，视具体OCR稳定性而定，这里只做基础清理）

        # --- 2. 解析表格数据 ---
        # 去除 \begin... 和 \end... 标签
        table_content = re.sub(r'\\begin{tabular}\{.*?\}', '', table_raw)
        table_content = table_content.replace(r'\end{tabular}', '')

        table_data = []

        # 按行分隔符 \\ 切分
        rows = table_content.split(r'\\')

        for row in rows:
            # 去除行内的 \hline 标记
            row = row.replace(r'\hline', '').strip()

            # 跳过空行
            if not row:
                continue

            # 按列分隔符 & 切分
            cols = row.split('&')
            cleaned_row = []
            for col in cols:
                # 清洗单元格内容
                val_str = clean_latex_math(col)
                # 尝试转换类型（如 '30' -> 30）
                val = parse_value(val_str)
                cleaned_row.append(val)

            if cleaned_row:
                table_data.append(cleaned_row)

        # --- 3. 构建结果 ---
        return {
            "problem_text": problem_text,
            "table": table_data
        }

    def parse_table_and_extra(self, result, y_threshold=30):
        """
        从 PaddleOCR 结果中解析出表格数据和额外文本
        :param result: ocr.ocr() 返回的结果（列表，第一个元素是字典）
        :param y_threshold: 判定同一行的 y 坐标差阈值（像素）
        :return: (table_2d_list, extra_text_list)
        """
        data = result[0]
        boxes = data['rec_boxes']  # shape: (n, 4)
        texts = data['rec_texts']  # list of str

        # 计算每个框的中心 y 坐标
        centers = []
        for box in boxes:
            y_center = (box[1] + box[3]) / 2
            centers.append(y_center)

        # 按 y 中心排序（升序）
        sorted_indices = np.argsort(centers)
        sorted_texts = [texts[i] for i in sorted_indices]
        sorted_centers = [centers[i] for i in sorted_indices]
        sorted_boxes = [boxes[i] for i in sorted_indices]

        # 根据 y 坐标相近性分组为行
        rows = []  # 每个元素是 (行平均y, 该行的文本列表（按x排序）)
        current_row_texts = []
        current_row_boxes = []
        current_row_y = None

        for i, (text, center_y, box) in enumerate(zip(sorted_texts, sorted_centers, sorted_boxes)):
            if current_row_y is None:
                current_row_y = center_y
                current_row_texts.append(text)
                current_row_boxes.append(box)
            else:
                if abs(center_y - current_row_y) <= y_threshold:
                    # 属于同一行
                    current_row_texts.append(text)
                    current_row_boxes.append(box)
                else:
                    # 新行开始，先按 x 排序当前行并保存
                    # 按 x 中心排序
                    x_centers = [(box[0] + box[2]) / 2 for box in current_row_boxes]
                    sorted_by_x = sorted(zip(current_row_texts, x_centers), key=lambda x: x[1])
                    row_texts_sorted = [item[0] for item in sorted_by_x]
                    rows.append((current_row_y, row_texts_sorted))

                    # 重置
                    current_row_texts = [text]
                    current_row_boxes = [box]
                    current_row_y = center_y

        # 处理最后一行
        if current_row_texts:
            x_centers = [(box[0] + box[2]) / 2 for box in current_row_boxes]
            sorted_by_x = sorted(zip(current_row_texts, x_centers), key=lambda x: x[1])
            row_texts_sorted = [item[0] for item in sorted_by_x]
            rows.append((current_row_y, row_texts_sorted))

        # 识别表格主体：列数大于1且连续行数最多的行群
        # 先统计每行列数
        row_col_counts = [len(row[1]) for row in rows]

        # 找出列数大于1的连续行区间
        table_rows = []
        extra_rows = []
        i = 0
        while i < len(rows):
            if row_col_counts[i] > 1:
                start = i
                while i < len(rows) and row_col_counts[i] > 1:
                    i += 1
                end = i - 1
                # 如果这段连续行的行数超过1，认为是表格
                if end - start + 1 >= 2:
                    table_rows.extend(rows[start:end + 1])
                else:
                    # 只有一行且列数>1，可能是表头？但若孤立也作为额外处理
                    extra_rows.extend(rows[start:end + 1])
            else:
                extra_rows.append(rows[i])
                i += 1

        # 表格行按 y 排序（已经有序），提取文本二维列表
        table_data = [row[1] for row in table_rows]

        # 额外行可能是多行，但你的场景是单行，我们可以合并
        extra_text = " ".join([row[1][0] for row in extra_rows if row[1]])

        return table_data, extra_text

    def build_json_output(self, result):
        """
        根据PaddleOCR结果构建目标JSON字典，不转换数字，不修正文本。
        参数:
            result: ocr.ocr()返回的结果
        返回:
            符合要求的字典，可直接json.dumps()
        """
        # 解析表格和额外文本
        table, extra = self.parse_table_and_extra(result)

        # 如果表格为空，返回空结构
        if not table:
            return {"problem_text": extra, "table": []}

        # 如果extra第一个字符为“艮”，则将第一个字符改为“根”
        if extra and extra[0] == "艮":
            extra = extra[1:]
            extra = "根" + extra


        # 构建最终字典，所有单元格保持原始字符串，extra保持原始
        output = {
            "problem_text": extra,
            "table": table  # 已经是二维字符串列表
        }
        return output

    def _prepare_model_input(self, bert_dict):
        """
        参考 prepare_data_23k_1 逻辑构造 Tensor 输入
        """
        for key in ["input_ids", "row_ids", "col_ids", "segment_ids"]:
            if bert_dict.get(key) is None:
                raise ValueError(f"解答失败：模型输入项 {key} 为空，OCR 识别可能不完整。")

        input_ids = bert_dict["input_ids"]
        row_ids = bert_dict["row_ids"]
        col_ids = bert_dict["col_ids"]
        segment_ids = bert_dict["segment_ids"]
        attention_mask = [1] * len(input_ids)

        # 计算 TableFormer 关系矩阵
        relation_ids = get_relation_matrix(
            row_ids, col_ids, segment_ids, attention_mask, input_ids, self.bert_tokenizer.mask_token_id
        )

        return {
            'input_ids': torch.tensor([input_ids]).to(self.device),
            'attention_mask': torch.tensor([attention_mask]).to(self.device),
            'row_ids': torch.tensor([row_ids]).to(self.device),
            'col_ids': torch.tensor([col_ids]).to(self.device),
            'segment_ids': torch.tensor([segment_ids]).to(self.device),
            'relative_relation_ids': torch.tensor([relation_ids]).to(self.device)
        }

    def solve(self, image_path):
        total_start = time.time()
        step_times = {}
        try:
            # Step 1: OCR 识别
            # with torch.no_grad():
            #     res_ocr = self.ocr_model.chat(self.ocr_tokenizer, image_path, ocr_type='format')

            # Step 2: 格式转换
            # json_data = self._parse_latex_to_json(res_ocr)

            # print("正在调用 Kimi API 进行识别...")
            # json_data = self.ocr_engine.get_structured_data(image_path)

            ocr_start = time.time()
            # Step 1: 使用 PaddleOCR-VL 识别
            # predict 方法接受文件路径或 URL
            ocr_result = self.ocr_engine.ocr(image_path)  # 返回列表

            step_times['ocr'] = time.time() - ocr_start

            # Step 2: 转换为统一 JSON 格式
            json_data = self.build_json_output(ocr_result)

            if not json_data or "table" not in json_data:
                return {"status": "error", "message": "OCR 识别失败或未发现表格"}

            # Step 3: 数据预处理 (利用原有的 transfer_num_1)
            # 注意：这里需要传入一个包含单条数据的 list
            pairs = transfer_num_1([json_data])

            if not pairs:
                return {"status": "error", "message": "数字转换失败，请检查 OCR 识别结果是否包含有效数值"}

            input_seq, nums, num_pos, bert_dict = pairs[0]

            # 4. 构造模型 Tensor 输入
            model_inputs = self._prepare_model_input(bert_dict)

            # 5. 解答模型推理 (evaluate_tree)
            with torch.no_grad():
                from train_and_evaluate import evaluate_tree
                inference_start = time.time()
                test_res = evaluate_tree(
                    input_batch=None,  # EncoderRNN 内部直接使用 bert_input
                    input_length=len(bert_dict["input_ids"]),
                    generate_nums=self.generate_num_ids,
                    encoder=self.encoder,
                    predict=self.predict,
                    generate=self.generate,
                    merge=self.merge,
                    output_lang=self.output_lang,
                    num_pos=num_pos,
                    bert_input=model_inputs,
                    beam_size=5
                )
                step_times['inference'] = time.time() - inference_start

            # 6. 还原公式并计算结果
            expression_list = out_expression_list(test_res, self.output_lang, nums)

            # --- 修改开始 ---
            # 1. 获取原始前缀字符串（可选，用于调试）
            predicted_prefix = "".join(expression_list) if expression_list else "None"

            # 2. 转换为中缀表达式
            try:
                if expression_list:
                    predicted_infix = prefix_to_infix(expression_list)
                else:
                    predicted_infix = "None"
            except Exception as e:
                print(f"中缀转换失败: {e}")
                predicted_infix = predicted_prefix  # 失败则回退到前缀显示
            # --- 修改结束 ---

            try:
                # 注意：计算结果仍然建议使用前缀列表，因为 compute_prefix_expression 是稳定的
                answer = compute_prefix_expression(expression_list)
            except Exception as e:
                answer = f"计算错误: {str(e)}"

            total_time = time.time() - total_start

            # 打印各步骤耗时
            print("\n===== 处理耗时统计 =====")
            print(f"OCR 识别:          {step_times['ocr']:.4f} 秒")
            print(f"模型推理:          {step_times['inference']:.4f} 秒")
            print(f"总用时:            {total_time:.4f} 秒")
            print("========================\n")

            return {
                "structured_data": json_data,
                "expression": predicted_infix,  # 返回中缀表达式给前端
                "answer": str(answer)
            }
        except Exception as e:
            import traceback
            traceback.print_exc()  # 打印详细错误到控制台
            return {"status": "error", "message": f"内部错误: {str(e)}"}