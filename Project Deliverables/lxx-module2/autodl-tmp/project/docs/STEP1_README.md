# 第一步：PDF解析使用说明

## 快速开始（3步走）

### Step 1. 安装依赖
```bash
pip install pdfplumber pytesseract pdf2image pillow
```

**额外安装（Windows）：**
- Tesseract OCR：https://github.com/UB-Mannheim/tesseract/wiki
  - 安装时勾选"Chinese Simplified"语言包
  - 安装后记下路径，如 `C:\Program Files\Tesseract-OCR\tesseract.exe`
- Poppler：https://github.com/oschwartz10612/poppler-windows/releases
  - 解压后将 `bin` 目录加入系统PATH

**额外安装（Mac）：**
```bash
brew install tesseract tesseract-lang poppler
```

---

### Step 2. 配置文件路径

打开 `step1_pdf_parser.py`，修改顶部 CONFIG：

```python
CONFIG = {
    "PDF_DIR": "./textbook_pdfs",   # 改成你的PDF文件夹路径
    "OUTPUT_DIR": "./output_step1",  # 输出目录（自动创建）
    "TESSERACT_CMD": r"C:\Program Files\Tesseract-OCR\tesseract.exe",  # Windows填这里
    ...
}
```

**PDF文件命名建议（方便自动识别年级）：**
```
textbook_pdfs/
├── 历史_七年级上.pdf
├── 历史_七年级下.pdf
├── 历史_八年级上.pdf
├── 历史_八年级下.pdf
├── 历史_九年级上.pdf
└── 历史_九年级下.pdf
```

---

### Step 3. 运行
```bash
python step1_pdf_parser.py
```

---

## 输出文件说明

```
output_step1/
├── 历史_七年级上_parsed.json     # 每册课本的结构化解析结果
├── 历史_七年级下_parsed.json
├── ...
├── step1_report.txt              # 解析统计报告（含论文可用数据）
└── step1_structure_preview.txt   # 章节结构预览（检查解析质量用）
```

### JSON结构示例
```json
{
  "metadata": {
    "source_file": "历史_七年级上",
    "grade": "七年级上",
    "parse_time": "2025-03-08T10:00:00"
  },
  "chapters": [
    {
      "chapter_title": "第一单元 史前时期：原始社会与中华文明的起源",
      "lessons": [
        {
          "lesson_title": "第1课 远古时期的人类活动",
          "raw_text": "... 正文内容 ...",
          "page_range": [3, 8]
        }
      ]
    }
  ],
  "raw_pages": [...],
  "stats": {
    "total_pages": 120,
    "text_pages": 85,
    "ocr_pages": 35,
    "total_chars": 98000,
    "chapters_found": 28
  }
}
```

---

## 常见问题

**Q：OCR识别的文字乱码/效果很差？**
A：人教版扫描件质量不一，可尝试：
- 提高 `dpi=200` 到 `dpi=300`
- 检查Tesseract是否正确安装中文语言包
- 部分页面效果差属正常，后续第二轮会进一步清洗

**Q：章节标题没有被正确识别？**
A：打开 `step1_structure_preview.txt` 检查章节结构。
若识别有误，调整 CONFIG 中的 `CHAPTER_PATTERNS` 正则表达式。

**Q：某册PDF完全没提取到文字？**
A：该PDF可能是纯扫描件且OCR工具未安装，
先确认Tesseract安装正确，再重新运行。

---

## 论文写作说明（第3章 3.1节参考）

运行完成后，查看 `step1_report.txt` 中的"论文写作参考数据"部分，
该段落可直接作为论文第3章数据集构建章节的数据描述文字使用。

**关键指标记录（写进论文表格）：**
| 年级 | 总页数 | 直接提取页 | OCR页 | 提取字符数 | 章节数 |
|------|--------|------------|-------|------------|--------|
| 七年级上 | - | - | - | - | - |
| ... | ... | ... | ... | ... | ... |

---

完成第一步后，告知结果（特别是章节识别是否正常），
我们立即进入 **第二步：知识点候选识别与清洗**。
