"""
=============================================================
第一轮：PDF解析 → 获取原始章节文本
课题：基于语义分析和关键词匹配的中文题目知识点溯源和相似题推荐
=============================================================

【论文写作参考 - 第3章 数据集构建 3.1节】
本节描述知识点数据集构建的第一轮处理：原始文本提取。
针对人教版初中历史教材PDF的混合特性（部分页面为可选中文字，
部分页面为扫描图像），本文采用分层解析策略：
  - 对含文本层的页面，使用pdfplumber直接提取文字；
  - 对纯图像页面（文字层字符数<阈值），调用pytesseract进行OCR识别；
最终按章节结构组织文本，输出供后续处理的结构化JSON文件。

【运行环境依赖】
pip install pdfplumber pytesseract pdf2image pillow
- Windows需安装Tesseract: https://github.com/UB-Mannheim/tesseract/wiki
  安装后在下方 TESSERACT_CMD 中填写路径
- 需安装poppler (pdf2image依赖):
  Windows: https://github.com/oschwartz10612/poppler-windows/releases
  Mac: brew install poppler

【使用方法】
1. 修改下方 CONFIG 区域的路径配置
2. python step1_pdf_parser.py
3. 输出文件见 OUTPUT_DIR
"""

import os
import re
import json
import logging
from pathlib import Path
from datetime import datetime

# ─── 依赖导入（含友好错误提示）────────────────────────────────────────
try:
    import pdfplumber
except ImportError:
    raise ImportError("请先运行: pip install pdfplumber")

try:
    from pdf2image import convert_from_path
    from PIL import Image
    import pytesseract
    OCR_AVAILABLE = True
except ImportError:
    OCR_AVAILABLE = False
    print("[警告] pdf2image / pytesseract 未安装，扫描页将跳过OCR，仅提取可选文字页。")
    print("       若需OCR，运行: pip install pytesseract pdf2image pillow")

# ─── CONFIG：请根据实际情况修改 ────────────────────────────────────────
CONFIG = {
    # PDF文件夹路径（将所有课本PDF放入此文件夹）
    "PDF_DIR": "./textbook_pdfs",

    # 输出目录
    "OUTPUT_DIR": "./output_step1",

    # Tesseract可执行文件路径（Windows用户必填，Mac/Linux通常留空）
    # Windows示例: r"C:\Program Files\Tesseract-OCR\tesseract.exe"
    "TESSERACT_CMD": "",

    # OCR语言（中文简体+英文）
    "TESSERACT_LANG": "chi_sim+eng",

    # 判断"纯图像页"的阈值：页面提取到的字符数少于此值则触发OCR
    "OCR_TRIGGER_CHAR_COUNT": 50,

    # 章节标题匹配规则（人教版历史教材常见格式）
    # 可根据实际目录结构调整
    "CHAPTER_PATTERNS": [
        r"^第[一二三四五六七八九十百]+单元",      # 单元标题
        r"^第[一二三四五六七八九十百]+课",          # 课标题
        r"^Unit\s*\d+",                             # 英文单元（备用）
        r"^\d+[\.\s]",                              # 数字编号章节
    ],

    # 人教版7-9年级历史课本文件名关键词（用于自动识别年级）
    "GRADE_KEYWORDS": {
        "七年级上": ["7上", "七上", "grade7_1", "7a"],
        "七年级下": ["7下", "七下", "grade7_2", "7b"],
        "八年级上": ["8上", "八上", "grade8_1", "8a"],
        "八年级下": ["8下", "八下", "grade8_2", "8b"],
        "九年级上": ["9上", "九上", "grade9_1", "9a"],
        "九年级下": ["9下", "九下", "grade9_2", "9b"],
    },

    # 需要过滤掉的噪声内容关键词（页眉、页脚等）
    "NOISE_PATTERNS": [
        r"^\d+$",                    # 纯页码
        r"^人教版$",
        r"^历史$",
        r"^初中历史$",
        r".*版权所有.*",
        r".*教育部.*审定.*",
    ],
}

# ─── 日志配置 ──────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler("step1_parse.log", encoding="utf-8"),
    ]
)
logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════════
# 工具函数
# ═══════════════════════════════════════════════════════════════════════

def setup_tesseract():
    """配置Tesseract路径"""
    if CONFIG["TESSERACT_CMD"] and OCR_AVAILABLE:
        pytesseract.pytesseract.tesseract_cmd = CONFIG["TESSERACT_CMD"]


def detect_grade(filename: str) -> str:
    """根据文件名自动识别年级"""
    filename_lower = filename.lower()
    for grade, keywords in CONFIG["GRADE_KEYWORDS"].items():
        for kw in keywords:
            if kw.lower() in filename_lower:
                return grade
    return "未知年级"


def is_noise(line: str) -> bool:
    """判断一行文字是否为噪声（页眉页脚等）"""
    line = line.strip()
    if not line:
        return True
    for pattern in CONFIG["NOISE_PATTERNS"]:
        if re.match(pattern, line):
            return True
    return False


def detect_chapter(line: str) -> str | None:
    """检测是否为章节标题，返回标题文字或None"""
    line = line.strip()
    for pattern in CONFIG["CHAPTER_PATTERNS"]:
        if re.match(pattern, line):
            return line
    return None


def clean_text(text: str) -> str:
    """基础文本清洗"""
    # 合并多余空白
    text = re.sub(r'[ \t]+', ' ', text)
    # 去除重复换行
    text = re.sub(r'\n{3,}', '\n\n', text)
    # 去除全角空格
    text = text.replace('\u3000', ' ')
    return text.strip()


# ═══════════════════════════════════════════════════════════════════════
# 核心解析类
# ═══════════════════════════════════════════════════════════════════════

class PDFParser:
    """
    混合型PDF解析器
    策略：pdfplumber提取文字层 → 字符数不足时OCR → 按章节结构化
    """

    def __init__(self, pdf_path: str, grade: str):
        self.pdf_path = pdf_path
        self.grade = grade
        self.filename = Path(pdf_path).stem
        self.stats = {
            "total_pages": 0,
            "text_pages": 0,      # 直接提取文字的页数
            "ocr_pages": 0,       # OCR处理的页数
            "skipped_pages": 0,   # 跳过的页数
            "total_chars": 0,
            "chapters_found": 0,
        }

    def extract_page_text_direct(self, page) -> str:
        """使用pdfplumber直接提取页面文字"""
        try:
            text = page.extract_text()
            return text if text else ""
        except Exception as e:
            logger.warning(f"直接提取失败: {e}")
            return ""

    def extract_page_text_ocr(self, page_image: Image.Image) -> str:
        """对图像页面进行OCR"""
        if not OCR_AVAILABLE:
            return ""
        try:
            text = pytesseract.image_to_string(
                page_image,
                lang=CONFIG["TESSERACT_LANG"],
                config="--psm 6"  # 假设统一文本块
            )
            return text
        except Exception as e:
            logger.warning(f"OCR失败: {e}")
            return ""

    def parse(self) -> dict:
        """
        主解析流程
        返回结构：
        {
          "metadata": {...},
          "chapters": [
            {
              "chapter_title": "第一单元 史前时期",
              "lessons": [
                {
                  "lesson_title": "第1课 ...",
                  "raw_text": "...",
                  "page_range": [start, end]
                }
              ]
            }
          ],
          "raw_pages": [...],  # 按页保存的原始文本（供调试）
          "stats": {...}
        }
        """
        logger.info(f"开始解析: {self.filename} ({self.grade})")
        result = {
            "metadata": {
                "source_file": self.filename,
                "grade": self.grade,
                "parse_time": datetime.now().isoformat(),
                "parser_version": "1.0",
            },
            "chapters": [],
            "raw_pages": [],
            "stats": self.stats,
        }

        # 尝试加载PDF转图像（供OCR使用）
        page_images = {}
        if OCR_AVAILABLE:
            try:
                logger.info("  正在将PDF转换为图像（用于OCR备用）...")
                images = convert_from_path(self.pdf_path, dpi=200)
                page_images = {i: img for i, img in enumerate(images)}
                logger.info(f"  转换完成，共 {len(images)} 页")
            except Exception as e:
                logger.warning(f"  PDF转图像失败（将跳过OCR）: {e}")

        # 按章节组织的临时结构
        current_unit = None
        current_lesson = None
        current_text_lines = []
        current_page_start = 1

        with pdfplumber.open(self.pdf_path) as pdf:
            self.stats["total_pages"] = len(pdf.pages)
            logger.info(f"  共 {len(pdf.pages)} 页，开始逐页处理...")

            for page_num, page in enumerate(pdf.pages):
                # 1. 优先尝试直接提取
                direct_text = self.extract_page_text_direct(page)

                if len(direct_text.strip()) >= CONFIG["OCR_TRIGGER_CHAR_COUNT"]:
                    page_text = direct_text
                    self.stats["text_pages"] += 1
                    method = "direct"
                else:
                    # 2. 字符不足，触发OCR
                    if page_num in page_images:
                        logger.info(f"  第{page_num+1}页触发OCR（直接提取仅{len(direct_text.strip())}字符）")
                        page_text = self.extract_page_text_ocr(page_images[page_num])
                        self.stats["ocr_pages"] += 1
                        method = "ocr"
                    else:
                        page_text = direct_text
                        self.stats["skipped_pages"] += 1
                        method = "skip"

                # 保存原始页数据
                result["raw_pages"].append({
                    "page_num": page_num + 1,
                    "method": method,
                    "char_count": len(page_text.strip()),
                    "text": clean_text(page_text),
                })
                self.stats["total_chars"] += len(page_text.strip())

                # 3. 按行分析章节结构
                for line in page_text.split('\n'):
                    line = line.strip()
                    if not line or is_noise(line):
                        continue

                    chapter_title = detect_chapter(line)
                    if chapter_title:
                        # 判断是单元标题还是课标题
                        is_unit = re.match(r"^第[一二三四五六七八九十百]+单元", chapter_title)
                        is_lesson = re.match(r"^第[一二三四五六七八九十百\d]+课", chapter_title)

                        if is_unit:
                            # 保存上一课
                            if current_lesson and current_text_lines:
                                current_lesson["raw_text"] = "\n".join(current_text_lines)
                                current_lesson["page_range"][1] = page_num + 1

                            # 保存上一单元
                            if current_unit:
                                if current_lesson:
                                    current_unit["lessons"].append(current_lesson)
                                result["chapters"].append(current_unit)

                            # 新建单元
                            current_unit = {
                                "chapter_title": chapter_title,
                                "lessons": [],
                            }
                            current_lesson = None
                            current_text_lines = []
                            self.stats["chapters_found"] += 1

                        elif is_lesson:
                            # 保存上一课
                            if current_lesson and current_text_lines:
                                current_lesson["raw_text"] = "\n".join(current_text_lines)
                                current_lesson["page_range"][1] = page_num + 1
                                if current_unit:
                                    current_unit["lessons"].append(current_lesson)
                                else:
                                    # 没有单元标题直接出现的课
                                    result["chapters"].append({
                                        "chapter_title": "未归单元",
                                        "lessons": [current_lesson],
                                    })

                            current_lesson = {
                                "lesson_title": chapter_title,
                                "raw_text": "",
                                "page_range": [page_num + 1, page_num + 1],
                            }
                            current_text_lines = []
                    else:
                        current_text_lines.append(line)

            # 收尾：保存最后一课和单元
            if current_lesson:
                current_lesson["raw_text"] = "\n".join(current_text_lines)
                current_lesson["page_range"][1] = self.stats["total_pages"]
                if current_unit:
                    current_unit["lessons"].append(current_lesson)
                    result["chapters"].append(current_unit)

        logger.info(f"  解析完成: 文字页={self.stats['text_pages']}, "
                    f"OCR页={self.stats['ocr_pages']}, "
                    f"跳过={self.stats['skipped_pages']}, "
                    f"总字符={self.stats['total_chars']}, "
                    f"检测章节={self.stats['chapters_found']}")

        return result


# ═══════════════════════════════════════════════════════════════════════
# 批量处理 & 统计报告
# ═══════════════════════════════════════════════════════════════════════

def process_all_pdfs():
    """批量处理PDF_DIR下的所有PDF文件"""
    setup_tesseract()

    pdf_dir = Path(CONFIG["PDF_DIR"])
    output_dir = Path(CONFIG["OUTPUT_DIR"])
    output_dir.mkdir(parents=True, exist_ok=True)

    if not pdf_dir.exists():
        logger.error(f"PDF目录不存在: {pdf_dir.resolve()}")
        logger.info("请创建目录并将课本PDF放入其中，然后重新运行。")
        # 创建示例目录
        pdf_dir.mkdir(parents=True, exist_ok=True)
        logger.info(f"已自动创建目录: {pdf_dir.resolve()}")
        return

    pdf_files = list(pdf_dir.glob("*.pdf"))
    if not pdf_files:
        logger.warning(f"在 {pdf_dir.resolve()} 中未找到PDF文件")
        return

    logger.info(f"找到 {len(pdf_files)} 个PDF文件，开始处理...")

    all_stats = []
    all_results = []

    for pdf_path in sorted(pdf_files):
        grade = detect_grade(pdf_path.name)
        parser = PDFParser(str(pdf_path), grade)

        try:
            result = parser.parse()
            all_results.append(result)

            # 保存单个课本的解析结果
            out_file = output_dir / f"{pdf_path.stem}_parsed.json"
            with open(out_file, "w", encoding="utf-8") as f:
                json.dump(result, f, ensure_ascii=False, indent=2)
            logger.info(f"  已保存: {out_file.name}")

            all_stats.append({
                "file": pdf_path.name,
                "grade": grade,
                **result["stats"],
                "chapters_count": len(result["chapters"]),
            })

        except Exception as e:
            logger.error(f"处理 {pdf_path.name} 失败: {e}", exc_info=True)

    # 生成汇总统计报告
    generate_report(all_stats, all_results, output_dir)

    return all_results


def generate_report(stats_list: list, results: list, output_dir: Path):
    """
    生成解析统计报告（可直接写入论文附录或第3章数据描述部分）
    """
    if not stats_list:
        return

    total_pages = sum(s["total_pages"] for s in stats_list)
    total_text_pages = sum(s["text_pages"] for s in stats_list)
    total_ocr_pages = sum(s["ocr_pages"] for s in stats_list)
    total_chars = sum(s["total_chars"] for s in stats_list)
    total_chapters = sum(s["chapters_found"] for s in stats_list)

    report_lines = [
        "=" * 60,
        "第一轮PDF解析统计报告",
        f"生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "=" * 60,
        "",
        "【各课本解析情况】",
    ]

    for s in stats_list:
        report_lines.append(
            f"  {s['grade']} ({s['file']})："
            f" 共{s['total_pages']}页，"
            f"直接提取{s['text_pages']}页，"
            f"OCR处理{s['ocr_pages']}页，"
            f"检测章节{s['chapters_found']}个，"
            f"字符数{s['total_chars']:,}"
        )

    report_lines += [
        "",
        "【汇总统计】",
        f"  课本数量：{len(stats_list)} 册",
        f"  总页数：{total_pages} 页",
        f"  直接提取页：{total_text_pages} 页 ({total_text_pages/total_pages*100:.1f}%)",
        f"  OCR处理页：{total_ocr_pages} 页 ({total_ocr_pages/total_pages*100:.1f}%)",
        f"  总字符数：{total_chars:,}",
        f"  检测章节数：{total_chapters}",
        "",
        "【论文写作参考数据（第3章数据集构建）】",
        f"  本文共收集人教版初中历史教材 {len(stats_list)} 册（七至九年级），",
        f"  合计 {total_pages} 页。其中 {total_text_pages} 页（{total_text_pages/total_pages*100:.1f}%）",
        f"  含有可直接提取的文字层，{total_ocr_pages} 页（{total_ocr_pages/total_pages*100:.1f}%）",
        f"  为扫描图像，采用Tesseract OCR进行文字识别。",
        f"  第一轮解析共提取 {total_chars:,} 个字符，",
        f"  识别单元/课标题 {total_chapters} 个，完成原始文本的结构化存储。",
        "",
        "=" * 60,
    ]

    report_text = "\n".join(report_lines)
    print("\n" + report_text)

    report_file = output_dir / "step1_report.txt"
    with open(report_file, "w", encoding="utf-8") as f:
        f.write(report_text)
    logger.info(f"统计报告已保存: {report_file}")

    # 同时输出章节结构预览（帮助检查解析质量）
    preview_lines = ["=" * 60, "章节结构预览（前3册）", "=" * 60]
    for result in results[:3]:
        preview_lines.append(f"\n📚 {result['metadata']['grade']} - {result['metadata']['source_file']}")
        for ch in result["chapters"][:5]:
            preview_lines.append(f"  📖 {ch['chapter_title']} ({len(ch['lessons'])}课)")
            for ls in ch["lessons"][:3]:
                char_count = len(ls["raw_text"])
                preview_lines.append(f"      └─ {ls['lesson_title']} [p{ls['page_range'][0]}-{ls['page_range'][1]}, {char_count}字]")

    preview_text = "\n".join(preview_lines)
    print("\n" + preview_text)

    preview_file = output_dir / "step1_structure_preview.txt"
    with open(preview_file, "w", encoding="utf-8") as f:
        f.write(preview_text)


# ═══════════════════════════════════════════════════════════════════════
# 入口
# ═══════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("=" * 60)
    print("第一轮PDF解析 - 初中历史教材知识点数据集构建")
    print("=" * 60)
    print(f"\n配置：")
    print(f"  PDF目录: {Path(CONFIG['PDF_DIR']).resolve()}")
    print(f"  输出目录: {Path(CONFIG['OUTPUT_DIR']).resolve()}")
    print(f"  OCR可用: {OCR_AVAILABLE}")
    print(f"  OCR触发阈值: {CONFIG['OCR_TRIGGER_CHAR_COUNT']} 字符\n")

    results = process_all_pdfs()

    if results:
        print(f"\n✅ 第一轮解析完成！输出文件在: {Path(CONFIG['OUTPUT_DIR']).resolve()}")
        print("\n【下一步】运行 step2_knowledge_extraction.py 进行第二轮知识点候选识别")
    else:
        print("\n⚠️  没有成功解析的文件，请检查PDF目录和文件格式。")
