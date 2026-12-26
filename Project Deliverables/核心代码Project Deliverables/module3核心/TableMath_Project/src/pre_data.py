import random
import json
import copy
import re
import time
import numpy as np
from transformers import BertTokenizer

from MWPTokenizer import MWPTokenizer

PAD_token = 0

import torch

class Lang:
    """
    class to save the vocab and two dict: the word->index and index->word
    """
    def __init__(self):
        self.word2index = {}
        self.word2count = {}
        self.index2word = []
        self.n_words = 0  # Count word tokens
        self.num_start = 0

    def add_sen_to_vocab(self, sentence):  # add words of sentence to vocab
        for word in sentence:
            if re.search("N\d+|NUM|\d+", word):
                continue
            if word not in self.index2word:
                self.word2index[word] = self.n_words
                self.word2count[word] = 1
                self.index2word.append(word)
                self.n_words += 1
            else:
                self.word2count[word] += 1

    def trim(self, min_count):  # trim words below a certain count threshold
        keep_words = []

        for k, v in self.word2count.items():
            if v >= min_count:
                keep_words.append(k)

        # 修复除以零的错误
        if len(self.index2word) == 0:
            print('keep_words 0 / 0 = 0.0')
        else:
            print('keep_words %s / %s = %.4f' % (
                len(keep_words), len(self.index2word), len(keep_words) / len(self.index2word)
            ))

        # Reinitialize dictionaries
        self.word2index = {}
        self.word2count = {}
        self.index2word = []
        self.n_words = 0  # Count default tokens

        for word in keep_words:
            self.word2index[word] = self.n_words
            self.index2word.append(word)
            self.n_words += 1

    def build_input_lang(self, trim_min_count):  # build the input lang vocab and dict
        if trim_min_count > 0:
            self.trim(trim_min_count)
            self.index2word = ["PAD", "NUM", "UNK"] + self.index2word
        else:
            self.index2word = ["PAD", "NUM"] + self.index2word
        self.word2index = {}
        self.n_words = len(self.index2word)
        for i, j in enumerate(self.index2word):
            self.word2index[j] = i

    def build_output_lang(self, generate_num, copy_nums):  # build the output lang vocab and dict
        self.index2word = ["PAD", "EOS"] + self.index2word + generate_num + ["N" + str(i) for i in range(copy_nums)] +\
                          ["SOS", "UNK"]
        self.n_words = len(self.index2word)
        for i, j in enumerate(self.index2word):
            self.word2index[j] = i

    def build_output_lang_for_tree(self, generate_num, copy_nums):  # build the output lang vocab and dict
        self.num_start = len(self.index2word)

        self.index2word = self.index2word + generate_num + ["N" + str(i) for i in range(copy_nums)] + ["UNK"]
        self.n_words = len(self.index2word)

        for i, j in enumerate(self.index2word):
            self.word2index[j] = i


# === 新增辅助函数 (建议放在 load_raw_data 之前) ===
def get_relation_matrix(row_ids, col_ids, segment_ids, attention_mask, input_ids=None, mask_token_id=None):
    """
    计算 TableFormer 的 13 种相对位置关系矩阵
    """
    # 转为 tensor
    if not isinstance(row_ids, torch.Tensor):
        row_ids = torch.tensor(row_ids, dtype=torch.long)
        col_ids = torch.tensor(col_ids, dtype=torch.long)
        segment_ids = torch.tensor(segment_ids, dtype=torch.long)
        attention_mask = torch.tensor(attention_mask, dtype=torch.long)

    seq_len = len(row_ids)

    # 广播扩展为 (N, N)
    row_ids_i = row_ids.unsqueeze(1).expand(seq_len, seq_len)
    row_ids_j = row_ids.unsqueeze(0).expand(seq_len, seq_len)
    col_ids_i = col_ids.unsqueeze(1).expand(seq_len, seq_len)
    col_ids_j = col_ids.unsqueeze(0).expand(seq_len, seq_len)
    seg_i = segment_ids.unsqueeze(1).expand(seq_len, seq_len)
    seg_j = segment_ids.unsqueeze(0).expand(seq_len, seq_len)

    # [新增] 找到 [MASK] 的位置索引
    # 需要传入 input_ids 和 mask_token_id (通常是103)
    is_mask = torch.zeros((seq_len,), dtype=torch.bool)
    if input_ids is not None and mask_token_id is not None:
        if not isinstance(input_ids, torch.Tensor):
            input_ids = torch.tensor(input_ids, dtype=torch.long)
        is_mask = (input_ids == mask_token_id)

    # 广播 mask 位置
    is_mask_i = is_mask.unsqueeze(1).expand(seq_len, seq_len)
    is_mask_j = is_mask.unsqueeze(0).expand(seq_len, seq_len)

    # 基础掩码
    # 假设: segment_ids=0 为文本/问题, segment_ids=1 为表格
    # row_id=0 为表头(Header), row_id>0 为单元格
    is_query_i = (seg_i == 0)
    is_query_j = (seg_j == 0)
    is_table_i = (seg_i == 1)
    is_table_j = (seg_j == 1)

    is_header_i = is_table_i & (row_ids_i == 0)
    is_header_j = is_table_j & (row_ids_j == 0)
    is_cell_i = is_table_i & (row_ids_i > 0)
    is_cell_j = is_table_j & (row_ids_j > 0)

    same_row = (row_ids_i == row_ids_j)
    same_col = (col_ids_i == col_ids_j)

    # 初始化
    relations = torch.zeros((seq_len, seq_len), dtype=torch.long)

    # === 按照 TF 的逻辑 ID 修正 ===

    # 1. Cell 同行
    relations[is_cell_i & is_cell_j & same_row] += 1
    # 2. Cell 同列
    relations[is_cell_i & is_cell_j & same_col] += 2
    # (注: 如果既同行又同列，这里会自动变成 1+2=3，与 TF 逻辑一致)

    # 4. Header -> Cell (Same Col)
    relations[is_header_i & is_cell_j & same_col] = 4

    # 5. Sentence -> Cell (TF ID=5, 原 PyTorch ID=8)
    relations[is_query_i & is_cell_j] = 5

    # 6. Cell -> Header (Same Col) (TF ID=6, 原 PyTorch ID=5)
    relations[is_cell_i & is_header_j & same_col] = 6

    # 7 & 8. Header -> Header
    # 先全部设为 7
    relations[is_header_i & is_header_j] = 7
    # 如果是同一个 Header (Same Col)，TF 逻辑是 7+1=8
    relations[is_header_i & is_header_j & same_col] = 8  # 或者 +=1

    # 9. Sentence -> Header
    relations[is_query_i & is_header_j] = 9

    # 10. Cell -> Sentence (TF ID=10, 原 PyTorch ID=11)
    relations[is_cell_i & is_query_j] = 10

    # 11. Header -> Sentence (TF ID=11, 原 PyTorch ID=12)
    relations[is_header_i & is_query_j] = 11

    # 12. Sentence -> Sentence (TF ID=12, 原 PyTorch ID=10)
    relations[is_query_i & is_query_j] = 12

    # === [创新点：添加 MASK 相关的高优先级关系] ===
    # 假设 mask_token_id 对应的位置是 Target

    # 13. (保留给原有逻辑，如果没有用到13可以顺延)

    # 14. Target (MASK) <-> Text (Constraint)
    # 当 i 是 MASK, j 是 文本(seg=0) 时，或者反过来
    # 这让 MASK 能够特异性地关注问题文本中的数字
    relations[is_mask_i & is_query_j] = 13
    relations[is_query_i & is_mask_j] = 13

    # 15. Target (MASK) <-> Sibling Cells (Row/Col Peers)
    # 当 i 是 MASK, j 是 同行或同列的单元格时
    # 这让 MASK 能够特异性地关注这一行/列的其他数据
    relations[is_mask_i & is_cell_j & (same_row | same_col)] = 14
    relations[is_cell_i & is_mask_j & (same_row | same_col)] = 14

    # Mask padding
    valid_mask = attention_mask.unsqueeze(1) & attention_mask.unsqueeze(0)
    relations = relations * valid_mask

    return relations.numpy()

# for testing equation
# def out_equation(test, num_list):
#     test_str = ""
#     for c in test:
#         if c[0] == "N":
#             x = num_list[int(c[1:])]
#             if x[-1] == "%":
#                 test_str += "(" + x[:-1] + "/100.0" + ")"
#             else:
#                 test_str += x
#         elif c == "^":
#             test_str += "**"
#         elif c == "[":
#             test_str += "("
#         elif c == "]":
#             test_str += ")"
#         else:
#             test_str += c
#     return test_str
def to_nums(string):
    string = str(string)
    string = string.replace('%','/100')
    return eval(string)


def transfer_num_1(data):  # transfer num into "NUM"
    print("转换数字与构建TableFormer输入...")
    # 初始化 Tokenizer
    bert_tokenizer = BertTokenizer.from_pretrained("./chinese-bert-wwm-ext")
    mwp_tokenizer = MWPTokenizer()  # 初始化自定义分词器
    pattern = re.compile("\d*\(\d+/\d+\)\d*|\d+\.\d+%?|\d+%?")
    pairs = []

    for d in data:

        tokens = []
        row_ids = []
        col_ids = []
        segment_ids = []

        # [CLS]
        tokens.append("[CLS]")
        row_ids.append(0)
        col_ids.append(0)
        segment_ids.append(0)

        # 问题文本处理
        # 优先使用 problem_text
        if "problem_text" in d:
            # 使用 tokenizer 进行分词 (注意：这可能会切分数字，但我们后续会通过检查 token 内容来识别)
            p_tokens = mwp_tokenizer.tokenize(d["problem_text"])
            for t in p_tokens:
                tokens.append(t)
                row_ids.append(0)
                col_ids.append(0)
                segment_ids.append(0)

        # [SEP]
        tokens.append("[SEP]")
        row_ids.append(0)
        col_ids.append(0)
        segment_ids.append(0)

        # 表格处理
        table_data = d.get("table", [])
        mask_pos = -1  # [新增] 记录MASK的位置
        if table_data:
            for r_idx, row in enumerate(table_data):
                # 定义行号: 表头为0，数据行从1开始 (假设 table_data[0] 是表头)
                current_row_id = 0 if r_idx == 0 else r_idx
                for c_idx, cell_val in enumerate(row):
                    current_col_id = c_idx + 1
                    # [新增] 检测空值并替换为 [MASK]
                    if cell_val == "" or cell_val is None:
                        # 记录大致位置，后续在 real_input_ids 生成时会精确修正
                        tokens.append("[MASK]")
                        row_ids.append(current_row_id)
                        col_ids.append(current_col_id)
                        segment_ids.append(1)
                    else:
                        # 对单元格内容分词
                        cell_tokens = mwp_tokenizer.tokenize(str(cell_val))
                        for ct in cell_tokens:
                            tokens.append(ct)
                            row_ids.append(current_row_id)
                            col_ids.append(current_col_id)
                            segment_ids.append(1)  # 1 代表表格

        print("当前问题的tokens："+(" ".join(tokens)))


        # 2. 扫描 Tokens 序列，进行数字提取 (NUM processing)
        nums = []  # 存储提取出的数字值
        num_pos = []  # 存储数字在 input_ids 中的位置
        final_tokens = []  # 最终用于转 ID 的 token 列表 (数字被替换为 'n')

        # 辅助：为了 Copy 机制，我们需要一个 input_seq 列表，通常包含 NUM。
        # 在这个新逻辑下，input_seq 实际上就是 final_tokens (其中的 'n' 对应 NUM)

        for idx, token in enumerate(tokens):
            # 检查 token 是否为数字
            # 注意：BERT 分词后数字可能带有 ## 前缀 (虽不常见于纯数字，但为了健壮性)
            clean_token = token.replace("##", "")

            # 使用正则判断
            pos = re.search(pattern, clean_token)

            # 判断逻辑：完全匹配且是数字开头
            if pos and pos.start() == 0 and pos.end() == len(clean_token):
                nums.append(clean_token[pos.start(): pos.end()])
                final_tokens.append('n')  # 替换为 'n'
                # num_pos 将在生成 input_ids 后确定，或者现在记录 index?
                # 因为 final_tokens 和 input_ids 是一一对应的 (除了 UNK 可能)，所以 index 一致
                num_pos.append(len(final_tokens) - 1)
            else:
                final_tokens.append(token)

        print("当前问题的final_tokens："+(" ".join(final_tokens)))

        for i, j in enumerate(final_tokens):
            if j == "n":
                num_pos.append(i)

        # 4. 生成 Input IDs 并封装
        # 关键修改：因为 final_tokens 是词（word）级别的，而 BERT 是字/subword 级别的。
        # 我们不能直接 convert_tokens_to_ids(final_tokens)，因为 final_tokens 里可能有 "建筑工地" 这种不在 BERT 词表里的词。
        # 我们需要再次 tokenize，但要保持 ID 对齐。

        real_input_ids = []
        real_row_ids = []
        real_col_ids = []
        real_segment_ids = []
        real_num_pos = []  # 重新计算 num_pos
        real_position_ids = []  # [新增] 存储位置 ID

        # [新增] 状态追踪器
        last_segment = -1
        last_row = -1
        last_col = -1
        current_cell_pos = 0  # 单元格内的位置计数器
        global_query_pos = 0  # 问题部分的全局计数器

        # 遍历 final_tokens，逐个转为 BERT IDs
        # 如果是 'n'，它对应的就是一个 ID
        # 如果是普通词，可能会变成多个 ID

        current_idx = 0
        for i, token in enumerate(final_tokens):
            # 获取当前 token 的元数据
            cur_seg = segment_ids[i]
            cur_row = row_ids[i]
            cur_col = col_ids[i]
            if token == 'n':
                # 数字占位符
                sub_ids = bert_tokenizer.convert_tokens_to_ids(['n'])  # 通常是 [110] 之类
            elif token in ['[CLS]', '[SEP]']:
                sub_ids = bert_tokenizer.convert_tokens_to_ids([token])
            else:
                # 普通词，使用 BERT tokenizer 再次切分（变成字或subword）
                # 比如 "建筑工地" -> ["建", "筑", "工", "地"] -> IDs
                sub_tokens = bert_tokenizer.tokenize(token)
                sub_ids = bert_tokenizer.convert_tokens_to_ids(sub_tokens)

            # 记录数字位置：如果是 'n'，记录其在 real_input_ids 中的起始位置
            if token == 'n':
                # 注意：如果 'n' 被分成了多个 token（不太可能，但在某些 vocab 里可能），这里取第一个
                # 为了 Copy 机制，通常只取第一个 token 的位置
                real_num_pos.append(current_idx)

            # === [修改 2] 计算 Subword 的 Position IDs ===
            sub_pos_ids = []

            for _ in sub_ids:
                if cur_seg == 0:
                    # --- 如果是问题 (Query) ---
                    # 策略：问题部分通常保留全局顺序
                    sub_pos_ids.append(global_query_pos)
                    global_query_pos += 1
                else:
                    # --- 如果是表格 (Table) ---
                    # 判断是否进入了新的单元格
                    if cur_row != last_row or cur_col != last_col or cur_seg != last_segment:
                        current_cell_pos = 0  # 重置计数器！

                    sub_pos_ids.append(current_cell_pos)
                    current_cell_pos += 1

            # 更新状态
            last_segment = cur_seg
            last_row = cur_row
            last_col = cur_col

            # 扩展 IDs
            real_input_ids.extend(sub_ids)

            # 扩展结构特征，保持一致
            # 一个词变成 k 个字，这 k 个字拥有相同的 row/col/seg id
            k = len(sub_ids)
            real_row_ids.extend([row_ids[i]] * k)
            real_col_ids.extend([col_ids[i]] * k)
            real_segment_ids.extend([segment_ids[i]] * k)
            real_position_ids.extend(sub_pos_ids)  # [新增]

            current_idx += k

        # 截断处理
        max_len = 512
        if len(real_input_ids) > max_len:
            real_input_ids = real_input_ids[:max_len]
            real_row_ids = real_row_ids[:max_len]
            real_col_ids = real_col_ids[:max_len]
            real_segment_ids = real_segment_ids[:max_len]

            real_num_pos = [p for p in real_num_pos if p < max_len]

            real_position_ids = real_position_ids[:max_len]  # [新增]

        bert_inputs = {
            "input_ids": real_input_ids,
            "row_ids": real_row_ids,
            "col_ids": real_col_ids,
            "segment_ids": real_segment_ids,
            "position_ids": real_position_ids # [新增] 放入字典
        }

        # pairs 的第一个元素通常用于 input_cell，这里用 final_tokens (分好词的序列)
        # input_cell 会基于 input_lang (Lang类) 构建，Lang 类是基于空格分词的 vocab
        # 所以 final_tokens 这种分好词的列表正合适
        pairs.append((final_tokens, nums, real_num_pos, bert_inputs))

    return pairs

# Return a list of indexes, one for each word in the sentence, plus EOS
def indexes_from_sentence(lang, sentence, tree=False):
    res = []
    for word in sentence:
        if len(word) == 0:
            continue
        if word in lang.word2index:
            res.append(lang.word2index[word])
        else:
            res.append(lang.word2index["UNK"])
    if "EOS" in lang.index2word and not tree:
        res.append(lang.word2index["EOS"])
    return res


def prepare_data_23k_1(pairs_trained, pairs_tested, trim_min_count, generate_nums, copy_nums, tree=False):
    input_lang = Lang()
    output_lang = Lang()
    train_pairs = []
    test_pairs = []

    # 构建词表 (主要用于 Copy 机制和输出层)
    print("准备数据...")
    print("Indexing words...")
    for pair in pairs_trained:
        if not tree:
            input_lang.add_sen_to_vocab(pair[0])  # pair[0] 是 final_tokens (含 'n')
            output_lang.add_sen_to_vocab(pair[1])
        elif pair[-1]:
            input_lang.add_sen_to_vocab(pair[0])
            output_lang.add_sen_to_vocab(pair[1])

    input_lang.build_input_lang(trim_min_count)
    if tree:
        output_lang.build_output_lang_for_tree(generate_nums, copy_nums)
    else:
        output_lang.build_output_lang(generate_nums, copy_nums)

    # === 处理训练集 ===
    for pair in pairs_trained:
        # 解包 (input_seq, out_seq, nums, num_pos, bert_inputs)
        input_seq = pair[0]
        out_seq = pair[1]
        nums = pair[2]
        num_pos = pair[3]
        bert_dict = pair[4]  # 已经在 transfer_num_1 中计算好的 IDs

        # 1. 生成 num_stack (用于 Decoder 指针网络目标生成)
        num_stack = []
        for word in out_seq:
            temp_num = []
            flag_not = True
            if word not in output_lang.index2word:
                flag_not = False
                for i, j in enumerate(nums):
                    if j == word:
                        temp_num.append(i)
            if not flag_not and len(temp_num) != 0:
                num_stack.append(temp_num)
            if not flag_not and len(temp_num) == 0:
                num_stack.append([_ for _ in range(len(nums))])
        num_stack.reverse()

        # 2. 生成 input_cell (用于 input_lang 的索引，如果模型仍需 LSTM encoder 的话)
        # 如果完全转为 BERT，这个可能只用于兼容旧接口
        input_cell = indexes_from_sentence(input_lang, input_seq)
        output_cell = indexes_from_sentence(output_lang, out_seq, tree)

        if output_lang.word2index["UNK"] in output_cell:
            continue

        # 3. 计算 TableFormer 关系矩阵
        # 从 bert_dict 中取出 IDs
        input_ids = bert_dict["input_ids"]
        row_ids = bert_dict["row_ids"]
        col_ids = bert_dict["col_ids"]
        segment_ids = bert_dict["segment_ids"]

        attention_mask = [1] * len(input_ids)

        bert_tokenizer = BertTokenizer.from_pretrained("./chinese-bert-wwm-ext")
        relation_ids = get_relation_matrix(row_ids, col_ids, segment_ids, attention_mask, input_ids, bert_tokenizer.mask_token_id)

        # 4. 封装最终 Inputs 字典
        inputs = {
            'input_ids': torch.tensor([input_ids]),
            'attention_mask': torch.tensor([attention_mask]),
            'row_ids': torch.tensor([row_ids]),
            'col_ids': torch.tensor([col_ids]),
            'relative_relation_ids': torch.tensor([relation_ids]),
            'segment_ids': torch.tensor([segment_ids])
        }

        # 添加到 train_pairs
        train_pairs.append((input_cell, inputs['input_ids'].squeeze().size(0), output_cell, len(output_cell),
                            nums, num_pos, num_stack, inputs))

    print('Indexed %d words in input language, %d words in output' % (input_lang.n_words, output_lang.n_words))
    print('Number of training data %d' % (len(train_pairs)))

    # === 处理测试集 (逻辑同上) ===
    for pair in pairs_tested:
        input_seq = pair[0]
        out_seq = pair[1]
        nums = pair[2]
        num_pos = pair[3]
        bert_dict = pair[4]

        num_stack = []
        for word in out_seq:
            temp_num = []
            flag_not = True
            if word not in output_lang.index2word:
                flag_not = False
                for i, j in enumerate(nums):
                    if j == word:
                        temp_num.append(i)
            if not flag_not and len(temp_num) != 0:
                num_stack.append(temp_num)
            if not flag_not and len(temp_num) == 0:
                num_stack.append([_ for _ in range(len(nums))])
        num_stack.reverse()

        input_cell = indexes_from_sentence(input_lang, input_seq)
        output_cell = indexes_from_sentence(output_lang, out_seq, tree)

        if output_lang.word2index["UNK"] in output_cell:
            continue

        input_ids = bert_dict["input_ids"]
        row_ids = bert_dict["row_ids"]
        col_ids = bert_dict["col_ids"]
        segment_ids = bert_dict["segment_ids"]
        attention_mask = [1] * len(input_ids)

        bert_tokenizer = BertTokenizer.from_pretrained("./chinese-bert-wwm-ext")
        relation_ids = get_relation_matrix(row_ids, col_ids, segment_ids, attention_mask, input_ids, bert_tokenizer.mask_token_id)

        inputs = {
            'input_ids': torch.tensor([input_ids]),
            'attention_mask': torch.tensor([attention_mask]),
            'row_ids': torch.tensor([row_ids]),
            'col_ids': torch.tensor([col_ids]),
            'relative_relation_ids': torch.tensor([relation_ids]),
            'segment_ids': torch.tensor([segment_ids])
        }

        test_pairs.append((input_cell, inputs['input_ids'].squeeze().size(0), output_cell, len(output_cell),
                           pair[2], num_pos, num_stack, inputs))

    print('Number of testing data %d' % (len(test_pairs)))
    return input_lang, output_lang, train_pairs, test_pairs


# Pad a with the PAD symbol
def pad_seq(seq, seq_len, max_length):
    seq += [PAD_token for _ in range(max_length - seq_len)]
    return seq


# prepare the batches
def prepare_train_batch(pairs_to_batch, batch_size):
    pairs = copy.deepcopy(pairs_to_batch)
    random.shuffle(pairs)  # shuffle the pairs
    pos = 0
    input_lengths = []
    output_lengths = []
    nums_batches = []
    batches = []
    input_batches = []
    output_batches = []
    num_stack_batches = []  # save the num stack which
    num_pos_batches = []
    num_size_batches = []
    bert_input_batches = []
    while pos + batch_size < len(pairs):
        batches.append(pairs[pos:pos+batch_size])
        pos += batch_size
    batches.append(pairs[pos:])

    for batch in batches:
        batch = sorted(batch, key=lambda tp: tp[1], reverse=True)
        input_length = []
        output_length = []
        for _, i, _, j, _, _, _, _ in batch:
            input_length.append(i)
            output_length.append(j)
        input_lengths.append(input_length)
        output_lengths.append(output_length)
        input_len_max = input_length[0]
        output_len_max = max(output_length)
        input_batch = []
        output_batch = []
        num_batch = []
        num_stack_batch = []
        num_pos_batch = []
        num_size_batch = []
        bert_input_batch = []

        relation_ids_batch = []  # 新增: 用于收集 relation 矩阵

        # 计算当前 batch 的最大 BERT 序列长度 (用于 padding relation matrix)
        max_bert_len = 0
        for item in batch:
            max_bert_len = max(max_bert_len, item[7]['input_ids'].size(1))

        for i, li, j, lj, num, num_pos, num_stack, bert_input in batch:
            num_batch.append(len(num))
            input_batch.append(pad_seq(i, li, input_len_max))
            output_batch.append(pad_seq(j, lj, output_len_max))
            num_stack_batch.append(num_stack)
            num_pos_batch.append(num_pos)
            num_size_batch.append(len(num_pos))
            bert_input_batch.append(bert_input)

            # === 新增: 处理 relation_ids 的 padding ===
            # 取出 (Seq, Seq) 矩阵
            rel_matrix = bert_input['relative_relation_ids'].squeeze().numpy()
            curr_len = rel_matrix.shape[0]

            # 创建全 0 矩阵 (Max, Max)
            padded_rel = np.zeros((max_bert_len, max_bert_len), dtype=np.int64)
            # 填充左上角
            padded_rel[:curr_len, :curr_len] = rel_matrix

            # 存回 bert_input 或者单独返回
            # 为了最小化改动，我们将其更新回 bert_input 字典中，但 tensor 形状需统一
            bert_input['relative_relation_ids'] = torch.tensor(padded_rel).unsqueeze(0)  # (1, Max, Max)

        input_batches.append(input_batch)
        nums_batches.append(num_batch)
        output_batches.append(output_batch)
        num_stack_batches.append(num_stack_batch)
        num_pos_batches.append(num_pos_batch)
        num_size_batches.append(num_size_batch)
        bert_input_batches.append(bert_input_batch)
    return input_batches, input_lengths, output_batches, output_lengths, nums_batches, num_stack_batches, num_pos_batches, num_size_batches, bert_input_batches


def get_num_stack(eq, output_lang, num_pos):
    num_stack = []
    for word in eq:
        temp_num = []
        flag_not = True
        if word not in output_lang.index2word:
            flag_not = False
            for i, j in enumerate(num_pos):
                if j == word:
                    temp_num.append(i)
        if not flag_not and len(temp_num) != 0:
            num_stack.append(temp_num)
        if not flag_not and len(temp_num) == 0:
            num_stack.append([_ for _ in range(len(num_pos))])
    num_stack.reverse()
    return num_stack


def prepare_de_train_batch(pairs_to_batch, batch_size, output_lang, rate, english=False):
    pairs = []
    b_pairs = copy.deepcopy(pairs_to_batch)
    for pair in b_pairs:
        p = copy.deepcopy(pair)
        pair[2] = check_bracket(pair[2], english)

        temp_out = exchange(pair[2], rate)
        temp_out = check_bracket(temp_out, english)

        p[2] = indexes_from_sentence(output_lang, pair[2])
        p[3] = len(p[2])
        pairs.append(p)

        temp_out_a = allocation(pair[2], rate)
        temp_out_a = check_bracket(temp_out_a, english)

        if temp_out_a != pair[2]:
            p = copy.deepcopy(pair)
            p[6] = get_num_stack(temp_out_a, output_lang, p[4])
            p[2] = indexes_from_sentence(output_lang, temp_out_a)
            p[3] = len(p[2])
            pairs.append(p)

        if temp_out != pair[2]:
            p = copy.deepcopy(pair)
            p[6] = get_num_stack(temp_out, output_lang, p[4])
            p[2] = indexes_from_sentence(output_lang, temp_out)
            p[3] = len(p[2])
            pairs.append(p)

            if temp_out_a != pair[2]:
                p = copy.deepcopy(pair)
                temp_out_a = allocation(temp_out, rate)
                temp_out_a = check_bracket(temp_out_a, english)
                if temp_out_a != temp_out:
                    p[6] = get_num_stack(temp_out_a, output_lang, p[4])
                    p[2] = indexes_from_sentence(output_lang, temp_out_a)
                    p[3] = len(p[2])
                    pairs.append(p)
    print("this epoch training data is", len(pairs))
    random.shuffle(pairs)  # shuffle the pairs
    pos = 0
    input_lengths = []
    output_lengths = []
    nums_batches = []
    batches = []
    input_batches = []
    output_batches = []
    num_stack_batches = []  # save the num stack which
    num_pos_batches = []
    while pos + batch_size < len(pairs):
        batches.append(pairs[pos:pos+batch_size])
        pos += batch_size
    batches.append(pairs[pos:])

    for batch in batches:
        batch = sorted(batch, key=lambda tp: tp[1], reverse=True)
        input_length = []
        output_length = []
        for _, i, _, j, _, _, _ in batch:
            input_length.append(i)
            output_length.append(j)
        input_lengths.append(input_length)
        output_lengths.append(output_length)
        input_len_max = input_length[0]
        output_len_max = max(output_length)
        input_batch = []
        output_batch = []
        num_batch = []
        num_stack_batch = []
        num_pos_batch = []
        for i, li, j, lj, num, num_pos, num_stack in batch:
            num_batch.append(len(num))
            input_batch.append(pad_seq(i, li, input_len_max))
            output_batch.append(pad_seq(j, lj, output_len_max))
            num_stack_batch.append(num_stack)
            num_pos_batch.append(num_pos)
        input_batches.append(input_batch)
        nums_batches.append(num_batch)
        output_batches.append(output_batch)
        num_stack_batches.append(num_stack_batch)
        num_pos_batches.append(num_pos_batch)
    return input_batches, input_lengths, output_batches, output_lengths, nums_batches, num_stack_batches, num_pos_batches


# Multiplication exchange rate
def exchange(ex_copy, rate):
    ex = copy.deepcopy(ex_copy)
    idx = 1
    while idx < len(ex):
        s = ex[idx]
        if (s == "*" or s == "+") and random.random() < rate:
            lidx = idx - 1
            ridx = idx + 1
            if s == "+":
                flag = 0
                while not (lidx == -1 or ((ex[lidx] == "+" or ex[lidx] == "-") and flag == 0) or flag == 1):
                    if ex[lidx] == ")" or ex[lidx] == "]":
                        flag -= 1
                    elif ex[lidx] == "(" or ex[lidx] == "[":
                        flag += 1
                    lidx -= 1
                if flag == 1:
                    lidx += 2
                else:
                    lidx += 1

                flag = 0
                while not (ridx == len(ex) or ((ex[ridx] == "+" or ex[ridx] == "-") and flag == 0) or flag == -1):
                    if ex[ridx] == ")" or ex[ridx] == "]":
                        flag -= 1
                    elif ex[ridx] == "(" or ex[ridx] == "[":
                        flag += 1
                    ridx += 1
                if flag == -1:
                    ridx -= 2
                else:
                    ridx -= 1
            else:
                flag = 0
                while not (lidx == -1
                           or ((ex[lidx] == "+" or ex[lidx] == "-" or ex[lidx] == "*" or ex[lidx] == "/") and flag == 0)
                           or flag == 1):
                    if ex[lidx] == ")" or ex[lidx] == "]":
                        flag -= 1
                    elif ex[lidx] == "(" or ex[lidx] == "[":
                        flag += 1
                    lidx -= 1
                if flag == 1:
                    lidx += 2
                else:
                    lidx += 1

                flag = 0
                while not (ridx == len(ex)
                           or ((ex[ridx] == "+" or ex[ridx] == "-" or ex[ridx] == "*" or ex[ridx] == "/") and flag == 0)
                           or flag == -1):
                    if ex[ridx] == ")" or ex[ridx] == "]":
                        flag -= 1
                    elif ex[ridx] == "(" or ex[ridx] == "[":
                        flag += 1
                    ridx += 1
                if flag == -1:
                    ridx -= 2
                else:
                    ridx -= 1
            if lidx > 0 and ((s == "+" and ex[lidx - 1] == "-") or (s == "*" and ex[lidx - 1] == "/")):
                lidx -= 1
                ex = ex[:lidx] + ex[idx:ridx + 1] + ex[lidx:idx] + ex[ridx + 1:]
            else:
                ex = ex[:lidx] + ex[idx + 1:ridx + 1] + [s] + ex[lidx:idx] + ex[ridx + 1:]
            idx = ridx
        idx += 1
    return ex


def check_bracket(x, english=False):
    if english:
        for idx, s in enumerate(x):
            if s == '[':
                x[idx] = '('
            elif s == '}':
                x[idx] = ')'
        s = x[0]
        idx = 0
        if s == "(":
            flag = 1
            temp_idx = idx + 1
            while flag > 0 and temp_idx < len(x):
                if x[temp_idx] == ")":
                    flag -= 1
                elif x[temp_idx] == "(":
                    flag += 1
                temp_idx += 1
            if temp_idx == len(x):
                x = x[idx + 1:temp_idx - 1]
            elif x[temp_idx] != "*" and x[temp_idx] != "/":
                x = x[idx + 1:temp_idx - 1] + x[temp_idx:]
        while True:
            y = len(x)
            for idx, s in enumerate(x):
                if s == "+" and idx + 1 < len(x) and x[idx + 1] == "(":
                    flag = 1
                    temp_idx = idx + 2
                    while flag > 0 and temp_idx < len(x):
                        if x[temp_idx] == ")":
                            flag -= 1
                        elif x[temp_idx] == "(":
                            flag += 1
                        temp_idx += 1
                    if temp_idx == len(x):
                        x = x[:idx + 1] + x[idx + 2:temp_idx - 1]
                        break
                    elif x[temp_idx] != "*" and x[temp_idx] != "/":
                        x = x[:idx + 1] + x[idx + 2:temp_idx - 1] + x[temp_idx:]
                        break
            if y == len(x):
                break
        return x

    lx = len(x)
    for idx, s in enumerate(x):
        if s == "[":
            flag_b = 0
            flag = False
            temp_idx = idx
            while temp_idx < lx:
                if x[temp_idx] == "]":
                    flag_b += 1
                elif x[temp_idx] == "[":
                    flag_b -= 1
                if x[temp_idx] == "(" or x[temp_idx] == "[":
                    flag = True
                if x[temp_idx] == "]" and flag_b == 0:
                    break
                temp_idx += 1
            if not flag:
                x[idx] = "("
                x[temp_idx] = ")"
                continue
        if s == "(":
            flag_b = 0
            flag = False
            temp_idx = idx
            while temp_idx < lx:
                if x[temp_idx] == ")":
                    flag_b += 1
                elif x[temp_idx] == "(":
                    flag_b -= 1
                if x[temp_idx] == "[":
                    flag = True
                if x[temp_idx] == ")" and flag_b == 0:
                    break
                temp_idx += 1
            if not flag:
                x[idx] = "["
                x[temp_idx] = "]"
    return x


# Multiplication allocation rate
def allocation(ex_copy, rate):
    ex = copy.deepcopy(ex_copy)
    idx = 1
    lex = len(ex)
    while idx < len(ex):
        if (ex[idx] == "/" or ex[idx] == "*") and (ex[idx - 1] == "]" or ex[idx - 1] == ")"):
            ridx = idx + 1
            r_allo = []
            r_last = []
            flag = 0
            flag_mmd = False
            while ridx < lex:
                if ex[ridx] == "(" or ex[ridx] == "[":
                    flag += 1
                elif ex[ridx] == ")" or ex[ridx] == "]":
                    flag -= 1
                if flag == 0:
                    if ex[ridx] == "+" or ex[ridx] == "-":
                        r_last = ex[ridx:]
                        r_allo = ex[idx + 1: ridx]
                        break
                    elif ex[ridx] == "*" or ex[ridx] == "/":
                        flag_mmd = True
                        r_last = [")"] + ex[ridx:]
                        r_allo = ex[idx + 1: ridx]
                        break
                elif flag == -1:
                    r_last = ex[ridx:]
                    r_allo = ex[idx + 1: ridx]
                    break
                ridx += 1
            if len(r_allo) == 0:
                r_allo = ex[idx + 1:]
            flag = 0
            lidx = idx - 1
            flag_al = False
            flag_md = False
            while lidx > 0:
                if ex[lidx] == "(" or ex[lidx] == "[":
                    flag -= 1
                elif ex[lidx] == ")" or ex[lidx] == "]":
                    flag += 1
                if flag == 1:
                    if ex[lidx] == "+" or ex[lidx] == "-":
                        flag_al = True
                if flag == 0:
                    break
                lidx -= 1
            if lidx != 0 and ex[lidx - 1] == "/":
                flag_al = False
            if not flag_al:
                idx += 1
                continue
            elif random.random() < rate:
                temp_idx = lidx + 1
                temp_res = ex[:lidx]
                if flag_mmd:
                    temp_res += ["("]
                if lidx - 1 > 0:
                    if ex[lidx - 1] == "-" or ex[lidx - 1] == "*" or ex[lidx - 1] == "/":
                        flag_md = True
                        temp_res += ["("]
                flag = 0
                lidx += 1
                while temp_idx < idx - 1:
                    if ex[temp_idx] == "(" or ex[temp_idx] == "[":
                        flag -= 1
                    elif ex[temp_idx] == ")" or ex[temp_idx] == "]":
                        flag += 1
                    if flag == 0:
                        if ex[temp_idx] == "+" or ex[temp_idx] == "-":
                            temp_res += ex[lidx: temp_idx] + [ex[idx]] + r_allo + [ex[temp_idx]]
                            lidx = temp_idx + 1
                    temp_idx += 1
                temp_res += ex[lidx: temp_idx] + [ex[idx]] + r_allo
                if flag_md:
                    temp_res += [")"]
                temp_res += r_last
                return temp_res
        if ex[idx] == "*" and (ex[idx + 1] == "[" or ex[idx + 1] == "("):
            lidx = idx - 1
            l_allo = []
            temp_res = []
            flag = 0
            flag_md = False  # flag for x or /
            while lidx > 0:
                if ex[lidx] == "(" or ex[lidx] == "[":
                    flag += 1
                elif ex[lidx] == ")" or ex[lidx] == "]":
                    flag -= 1
                if flag == 0:
                    if ex[lidx] == "+":
                        temp_res = ex[:lidx + 1]
                        l_allo = ex[lidx + 1: idx]
                        break
                    elif ex[lidx] == "-":
                        flag_md = True  # flag for -
                        temp_res = ex[:lidx] + ["("]
                        l_allo = ex[lidx + 1: idx]
                        break
                elif flag == 1:
                    temp_res = ex[:lidx + 1]
                    l_allo = ex[lidx + 1: idx]
                    break
                lidx -= 1
            if len(l_allo) == 0:
                l_allo = ex[:idx]
            flag = 0
            ridx = idx + 1
            flag_al = False
            all_res = []
            while ridx < lex:
                if ex[ridx] == "(" or ex[ridx] == "[":
                    flag -= 1
                elif ex[ridx] == ")" or ex[ridx] == "]":
                    flag += 1
                if flag == 1:
                    if ex[ridx] == "+" or ex[ridx] == "-":
                        flag_al = True
                if flag == 0:
                    break
                ridx += 1
            if not flag_al:
                idx += 1
                continue
            elif random.random() < rate:
                temp_idx = idx + 1
                flag = 0
                lidx = temp_idx + 1
                while temp_idx < idx - 1:
                    if ex[temp_idx] == "(" or ex[temp_idx] == "[":
                        flag -= 1
                    elif ex[temp_idx] == ")" or ex[temp_idx] == "]":
                        flag += 1
                    if flag == 1:
                        if ex[temp_idx] == "+" or ex[temp_idx] == "-":
                            all_res += l_allo + [ex[idx]] + ex[lidx: temp_idx] + [ex[temp_idx]]
                            lidx = temp_idx + 1
                    if flag == 0:
                        break
                    temp_idx += 1
                if flag_md:
                    temp_res += all_res + [")"]
                elif ex[temp_idx + 1] == "*" or ex[temp_idx + 1] == "/":
                    temp_res += ["("] + all_res + [")"]
                temp_res += ex[temp_idx + 1:]
                return temp_res
        idx += 1
    return ex


def prepare_data_old(pairs_trained, pairs_tested, trim_min_count, generate_nums, copy_nums, tree=False):
    input_lang = Lang()
    output_lang = Lang()
    train_pairs = []
    test_pairs = []

    print("Indexing words...")
    for pair in pairs_trained:
        if not tree:
            input_lang.add_sen_to_vocab(pair[0])
            output_lang.add_sen_to_vocab(pair[1])
        elif pair[-1]:
            input_lang.add_sen_to_vocab(pair[0])
            output_lang.add_sen_to_vocab(pair[1])
    input_lang.build_input_lang(trim_min_count)
    if tree:
        output_lang.build_output_lang_for_tree(generate_nums, copy_nums)
    else:
        output_lang.build_output_lang(generate_nums, copy_nums)

    for pair in pairs_trained:
        num_stack = []
        for word in pair[1]:
            temp_num = []
            flag_not = True
            if word not in output_lang.index2word:
                flag_not = False
                for i, j in enumerate(pair[2]):
                    if j == word:
                        temp_num.append(i)

            if not flag_not and len(temp_num) != 0:
                num_stack.append(temp_num)
            if not flag_not and len(temp_num) == 0:
                num_stack.append([_ for _ in range(len(pair[2]))])

        num_stack.reverse()
        input_cell = indexes_from_sentence(input_lang, pair[0])
        output_cell = indexes_from_sentence(output_lang, pair[1], tree)
        # train_pairs.append((input_cell, len(input_cell), output_cell, len(output_cell),
        #                     pair[2], pair[3], num_stack, pair[4]))
        train_pairs.append((input_cell, len(input_cell), output_cell, len(output_cell),
                            pair[2], pair[3], num_stack, pair[4]))
    print('Indexed %d words in input language, %d words in output' % (input_lang.n_words, output_lang.n_words))
    print('Number of training data %d' % (len(train_pairs)))
    for pair in pairs_tested:
        num_stack = []
        for word in pair[1]:
            temp_num = []
            flag_not = True
            if word not in output_lang.index2word:
                flag_not = False
                for i, j in enumerate(pair[2]):
                    if j == word:
                        temp_num.append(i)

            if not flag_not and len(temp_num) != 0:
                num_stack.append(temp_num)
            if not flag_not and len(temp_num) == 0:
                num_stack.append([_ for _ in range(len(pair[2]))])

        num_stack.reverse()
        input_cell = indexes_from_sentence(input_lang, pair[0])
        output_cell = indexes_from_sentence(output_lang, pair[1], tree)
        # train_pairs.append((input_cell, len(input_cell), output_cell, len(output_cell),
        #                     pair[2], pair[3], num_stack, pair[4]))
        test_pairs.append((input_cell, len(input_cell), output_cell, len(output_cell),
                           pair[2], pair[3], num_stack,pair[4]))
    print('Number of testind data %d' % (len(test_pairs)))
    return input_lang, output_lang, train_pairs, test_pairs

def prepare_train_batch_old(pairs_to_batch, batch_size):
    pairs = copy.deepcopy(pairs_to_batch)
    random.shuffle(pairs)  # shuffle the pairs
    pos = 0
    input_lengths = []
    output_lengths = []
    nums_batches = []
    batches = []
    input_batches = []
    output_batches = []
    num_stack_batches = []  # save the num stack which
    num_pos_batches = []
    num_size_batches = []
    group_batches = []
    graph_batches = []
    num_value_batches = []
    while pos + batch_size < len(pairs):
        batches.append(pairs[pos:pos+batch_size])
        pos += batch_size
    batches.append(pairs[pos:])

    for batch in batches:
        batch = sorted(batch, key=lambda tp: tp[1], reverse=True)
        input_length = []
        output_length = []
        for _, i, _, j, _, _, _,_ in batch:
            input_length.append(i)
            output_length.append(j)
        input_lengths.append(input_length)
        output_lengths.append(output_length)
        input_len_max = input_length[0]
        output_len_max = max(output_length)
        input_batch = []
        output_batch = []
        num_batch = []
        num_stack_batch = []
        num_pos_batch = []
        num_size_batch = []
        group_batch = []
        num_value_batch = []
        for i, li, j, lj, num, num_pos, num_stack, group in batch:
            num_batch.append(len(num))
            input_batch.append(pad_seq(i, li, input_len_max))
            output_batch.append(pad_seq(j, lj, output_len_max))
            num_stack_batch.append(num_stack)
            num_pos_batch.append(num_pos)
            num_size_batch.append(len(num_pos))
            num_value_batch.append(num)
            group_batch.append(group)
            
        input_batches.append(input_batch)
        nums_batches.append(num_batch)
        output_batches.append(output_batch)
        num_stack_batches.append(num_stack_batch)
        num_pos_batches.append(num_pos_batch)
        num_size_batches.append(num_size_batch)
        num_value_batches.append(num_value_batch)
        group_batches.append(group_batch)
        graph_batches.append(0)
        
    return input_batches, input_lengths, output_batches, output_lengths, nums_batches, num_stack_batches, num_pos_batches, num_size_batches, num_value_batches, graph_batches