import torch
import torch.nn as nn
from transformers import BertModel
import math # [新增]
from transformers.models.bert.modeling_bert import BertEmbeddings # 导入基类
from transformers import BertTokenizer

# === [新增] 全局存储类，用于跨层传递关系矩阵 ===
class GlobalRelationStorage:
    relation_ids = None
    row_ids = None  # [新增]
    col_ids = None  # [新增]


class TableBertEmbeddings(BertEmbeddings):
    def __init__(self, config):
        super().__init__(config)
        # TAPAS 通常设置 Row/Col 词表大小为 512 (或 256)，维度需与 hidden_size (768) 一致
        # 这里设置为 512 以覆盖大多数表格尺寸
        self.row_embedding = nn.Embedding(512, config.hidden_size)
        self.col_embedding = nn.Embedding(512, config.hidden_size)

        # 初始化为 0 或很小的值，避免破坏预训练权重
        nn.init.zeros_(self.row_embedding.weight)
        nn.init.zeros_(self.col_embedding.weight)

    def forward(self, input_ids=None, token_type_ids=None, position_ids=None, inputs_embeds=None,
                past_key_values_length=0):
        # 1. 获取原始 BERT 的 embeddings (Word + Position + Segment)

        if input_ids is not None:
            input_shape = input_ids.size()
        else:
            input_shape = inputs_embeds.size()[:-1]

        seq_length = input_shape[1]

        # === [修改] 修复 create_position_ids_from_input_ids 缺失的问题 ===
        if position_ids is None:
            # 如果没有传入 position_ids，则生成默认的 [0, 1, 2, ..., seq_len-1]
            # 这种写法兼容最新的 transformers 库
            position_ids = torch.arange(seq_length, dtype=torch.long, device=self.position_embeddings.weight.device)
            position_ids = position_ids.unsqueeze(0).expand(input_shape)
        # ==============================================================

        if token_type_ids is None:
            token_type_ids = torch.zeros(input_shape, dtype=torch.long, device=self.position_embedding.weight.device)

        if inputs_embeds is None:
            inputs_embeds = self.word_embeddings(input_ids)

        token_type_embeddings = self.token_type_embeddings(token_type_ids)
        embeddings = inputs_embeds + token_type_embeddings

        if self.position_embedding_type == "absolute":
            position_embeddings = self.position_embeddings(position_ids)
            embeddings += position_embeddings

        # === [新增] TAPAS 行列编码注入 ===
        row_ids = GlobalRelationStorage.row_ids
        col_ids = GlobalRelationStorage.col_ids

        if row_ids is not None and col_ids is not None:
            # 确保设备一致
            if row_ids.device != embeddings.device:
                row_ids = row_ids.to(embeddings.device)
            if col_ids.device != embeddings.device:
                col_ids = col_ids.to(embeddings.device)

            row_embeds = self.row_embedding(row_ids)
            col_embeds = self.col_embedding(col_ids)

            # 叠加到总 Embedding 中
            embeddings += row_embeds
            embeddings += col_embeds
        # ================================

        embeddings = self.LayerNorm(embeddings)
        embeddings = self.dropout(embeddings)
        return embeddings

# === [新增] TableFormer 核心注意力层 ===
class TableSelfAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        if config.hidden_size % config.num_attention_heads != 0:
            raise ValueError(
                f"The hidden size ({config.hidden_size}) is not a multiple of the number of attention "
                f"heads ({config.num_attention_heads})"
            )
        self.num_attention_heads = config.num_attention_heads
        self.attention_head_size = int(config.hidden_size / config.num_attention_heads)
        self.all_head_size = self.num_attention_heads * self.attention_head_size

        self.query = nn.Linear(config.hidden_size, self.all_head_size)
        self.key = nn.Linear(config.hidden_size, self.all_head_size)
        self.value = nn.Linear(config.hidden_size, self.all_head_size)

        self.dropout = nn.Dropout(config.attention_probs_dropout_prob)

        # [TableFormer 特性] 13种关系的 Bias Embedding (13, num_heads)
        self.relation_bias_embedding = nn.Embedding(15, self.num_attention_heads)

    def transpose_for_scores(self, x):
        new_x_shape = x.size()[:-1] + (self.num_attention_heads, self.attention_head_size)
        x = x.view(*new_x_shape)
        return x.permute(0, 2, 1, 3)

    def forward(
            self,
            hidden_states,
            attention_mask=None,
            head_mask=None,
            encoder_hidden_states=None,
            encoder_attention_mask=None,
            past_key_value=None,
            output_attentions=False,
    ):
        mixed_query_layer = self.query(hidden_states)
        mixed_key_layer = self.key(hidden_states)
        mixed_value_layer = self.value(hidden_states)

        query_layer = self.transpose_for_scores(mixed_query_layer)
        key_layer = self.transpose_for_scores(mixed_key_layer)
        value_layer = self.transpose_for_scores(mixed_value_layer)

        # 计算原始 Attention Scores: (Batch, Heads, Seq, Seq)
        attention_scores = torch.matmul(query_layer, key_layer.transpose(-1, -2))
        attention_scores = attention_scores / math.sqrt(self.attention_head_size)

        if attention_mask is not None:
            # Apply the attention mask is (precomputed for all layers in BertModel)
            attention_scores = attention_scores + attention_mask

        # === [TableFormer 核心逻辑] 添加关系偏置 ===
        # 从全局存储中获取 relation_ids
        relative_relation_ids = GlobalRelationStorage.relation_ids

        if relative_relation_ids is not None:
            # relative_relation_ids shape: (Batch, Seq, Seq)
            # Embedding 查找 -> (Batch, Seq, Seq, Heads)
            rel_embeddings = self.relation_bias_embedding(relative_relation_ids)
            # 维度变换 -> (Batch, Heads, Seq, Seq) 以匹配 attention_scores
            rel_embeddings = rel_embeddings.permute(0, 3, 1, 2)
            # 加到 Logits 上
            attention_scores = attention_scores + rel_embeddings
        # ==========================================

        # Normalize the attention scores to probabilities.
        attention_probs = nn.Softmax(dim=-1)(attention_scores)
        attention_probs = self.dropout(attention_probs)

        context_layer = torch.matmul(attention_probs, value_layer)
        context_layer = context_layer.permute(0, 2, 1, 3).contiguous()
        new_context_layer_shape = context_layer.size()[:-2] + (self.all_head_size,)
        context_layer = context_layer.view(*new_context_layer_shape)

        outputs = (context_layer, attention_probs) if output_attentions else (context_layer,)
        return outputs

class GTS_Encoder(nn.Module):
    def __init__(self, input_size, embedding_size, hidden_size, n_layers=2, dropout=0.5):
        super(GTS_Encoder, self).__init__()

        self.input_size = input_size
        self.embedding_size = embedding_size
        self.hidden_size = hidden_size
        self.n_layers = n_layers
        self.dropout = dropout

        self.embedding = nn.Embedding(input_size, embedding_size, padding_idx=0)
        self.em_dropout = nn.Dropout(dropout)
        self.gru_pade = nn.GRU(embedding_size, hidden_size, n_layers, dropout=dropout, bidirectional=True)

    def forward(self, input_seqs, input_lengths, batch_graph, hidden=None):
        # Note: we run this all at once (over multiple batches of multiple sequences)
        embedded = self.embedding(input_seqs)  # S x B x E
        embedded = self.em_dropout(embedded)
        packed = torch.nn.utils.rnn.pack_padded_sequence(embedded, input_lengths)
        pade_hidden = hidden
        pade_outputs, pade_hidden = self.gru_pade(packed, pade_hidden)
        pade_outputs, _ = torch.nn.utils.rnn.pad_packed_sequence(pade_outputs)

        problem_output = pade_outputs[-1, :, :self.hidden_size] + pade_outputs[0, :, self.hidden_size:]
        pade_outputs = pade_outputs[:, :, :self.hidden_size] + pade_outputs[:, :, self.hidden_size:]  # S x B x H

        return pade_outputs, problem_output


class EncoderRNN(nn.Module):
    def __init__(self, input_size, embedding_size, hidden_size, n_layers=2, dropout=0.5):
        super(EncoderRNN, self).__init__()

        self.input_size = input_size
        self.embedding_size = embedding_size
        self.hidden_size = hidden_size
        self.n_layers = n_layers
        self.dropout = dropout

        self.embedding = nn.Embedding(input_size, embedding_size, padding_idx=0)
        self.em_dropout = nn.Dropout(dropout)
        self.gru = nn.GRU(embedding_size, hidden_size, n_layers, dropout=dropout, bidirectional=True)

    def forward(self, input_seqs, input_lengths, hidden=None):
        # Note: we run this all at once (over multiple batches of multiple sequences)
        embedded = self.embedding(input_seqs)  # S x B x E
        embedded = self.em_dropout(embedded)
        packed = torch.nn.utils.rnn.pack_padded_sequence(embedded, input_lengths)
        outputs, hidden = self.gru(packed, hidden)
        outputs, output_lengths = torch.nn.utils.rnn.pad_packed_sequence(outputs)  # unpack (back to padded)
        outputs = outputs[:, :, :self.hidden_size] + outputs[:, :, self.hidden_size:]  # Sum bidirectional outputs
        # S x B x H
        return outputs, hidden


class Attn(nn.Module):
    def __init__(self, hidden_size):
        super(Attn, self).__init__()
        self.hidden_size = hidden_size
        self.attn = nn.Linear(hidden_size * 2, hidden_size)
        self.score = nn.Linear(hidden_size, 1, bias=False)
        self.softmax = nn.Softmax(dim=1)

    def forward(self, hidden, encoder_outputs, seq_mask=None):
        max_len = encoder_outputs.size(0)
        repeat_dims = [1] * hidden.dim()
        repeat_dims[0] = max_len
        hidden = hidden.repeat(*repeat_dims)  # S x B x H
        # For each position of encoder outputs
        this_batch_size = encoder_outputs.size(1)
        energy_in = torch.cat((hidden, encoder_outputs), 2).view(-1, 2 * self.hidden_size)
        attn_energies = self.score(torch.tanh(self.attn(energy_in)))  # (S x B) x 1
        attn_energies = attn_energies.squeeze(1)
        attn_energies = attn_energies.view(max_len, this_batch_size).transpose(0, 1)  # B x S
        if seq_mask is not None:
            attn_energies = attn_energies.masked_fill_(seq_mask.bool(), -1e12)
        attn_energies = self.softmax(attn_energies)
        # Normalize energies to weights in range 0 to 1, resize to B x 1 x S
        return attn_energies.unsqueeze(1)


class AttnDecoderRNN(nn.Module):
    def __init__(
            self, hidden_size, embedding_size, input_size, output_size, n_layers=2, dropout=0.5):
        super(AttnDecoderRNN, self).__init__()

        # Keep for reference
        self.embedding_size = embedding_size
        self.hidden_size = hidden_size
        self.input_size = input_size
        self.output_size = output_size
        self.n_layers = n_layers
        self.dropout = dropout

        # Define layers
        self.em_dropout = nn.Dropout(dropout)
        self.embedding = nn.Embedding(input_size, embedding_size, padding_idx=0)
        self.gru = nn.GRU(hidden_size + embedding_size, hidden_size, n_layers, dropout=dropout)
        self.concat = nn.Linear(hidden_size * 2, hidden_size)
        self.out = nn.Linear(hidden_size, output_size)
        # Choose attention model
        self.attn = Attn(hidden_size)

    def forward(self, input_seq, last_hidden, encoder_outputs, seq_mask):
        # Get the embedding of the current input word (last output word)
        batch_size = input_seq.size(0)
        embedded = self.embedding(input_seq)
        embedded = self.em_dropout(embedded)
        embedded = embedded.view(1, batch_size, self.embedding_size)  # S=1 x B x N

        # Calculate attention from current RNN state and all encoder outputs;
        # apply to encoder outputs to get weighted average
        attn_weights = self.attn(last_hidden[-1].unsqueeze(0), encoder_outputs, seq_mask)
        context = attn_weights.bmm(encoder_outputs.transpose(0, 1))  # B x S=1 x N

        # Get current hidden state from input word and last hidden state
        rnn_output, hidden = self.gru(torch.cat((embedded, context.transpose(0, 1)), 2), last_hidden)

        # Attentional vector using the RNN hidden state and context vector
        # concatenated together (Luong eq. 5)
        output = self.out(torch.tanh(self.concat(torch.cat((rnn_output.squeeze(0), context.squeeze(1)), 1))))

        # Return final output, hidden state
        return output, hidden


class TreeNode:  # the class save the tree node
    def __init__(self, embedding, left_flag=False):
        self.embedding = embedding
        self.left_flag = left_flag


class Score(nn.Module):
    def __init__(self, input_size, hidden_size):
        super(Score, self).__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.attn = nn.Linear(hidden_size + input_size, hidden_size)
        self.score = nn.Linear(hidden_size, 1, bias=False)

    def forward(self, hidden, num_embeddings, num_mask=None):
        max_len = num_embeddings.size(1)
        repeat_dims = [1] * hidden.dim()
        repeat_dims[1] = max_len
        hidden = hidden.repeat(*repeat_dims)  # B x O x H
        # For each position of encoder outputs
        this_batch_size = num_embeddings.size(0)
        energy_in = torch.cat((hidden, num_embeddings), 2).view(-1, self.input_size + self.hidden_size)
        score = self.score(torch.tanh(self.attn(energy_in)))  # (B x O) x 1
        score = score.squeeze(1)
        score = score.view(this_batch_size, -1)  # B x O
        if num_mask is not None:
            score = score.masked_fill_(num_mask.bool(), -1e12)
        return score


class TreeAttn(nn.Module):
    def __init__(self, input_size, hidden_size):
        super(TreeAttn, self).__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.attn = nn.Linear(hidden_size + input_size, hidden_size)
        self.score = nn.Linear(hidden_size, 1)

    def forward(self, hidden, encoder_outputs, seq_mask=None):
        max_len = encoder_outputs.size(0)

        repeat_dims = [1] * hidden.dim()
        repeat_dims[0] = max_len
        hidden = hidden.repeat(*repeat_dims)  # S x B x H
        this_batch_size = encoder_outputs.size(1)

        energy_in = torch.cat((hidden, encoder_outputs), 2).view(-1, self.input_size + self.hidden_size)

        score_feature = torch.tanh(self.attn(energy_in))
        attn_energies = self.score(score_feature)  # (S x B) x 1
        attn_energies = attn_energies.squeeze(1)
        attn_energies = attn_energies.view(max_len, this_batch_size).transpose(0, 1)  # B x S
        if seq_mask is not None:
            attn_energies = attn_energies.masked_fill_(seq_mask.bool(), -1e12)
        attn_energies = nn.functional.softmax(attn_energies, dim=1)  # B x S

        return attn_energies.unsqueeze(1)


class EncoderSeqOne(nn.Module):
    def __init__(self, input_size, embedding_size, hidden_size, n_layers=2, dropout=0.5):
        super(EncoderSeqOne, self).__init__()

        self.hidden_size = hidden_size
        # self.bert_rnn = BertModel.from_pretrained("hfl/chinese-bert-wwm-ext")
        self.bert_rnn = BertModel.from_pretrained("./chinese-bert-wwm-ext")

    def forward(self, input_seqs, input_lengths, bert_encoding, hidden=None):
        # 从输入张量获取设备
        input_ids = bert_encoding['input_ids'].long()
        device = input_ids.device  # 关键：获取当前设备
        # Note: we run this all at once (over multiple batches of multiple sequences)
        length_max = max([i['input_ids'].squeeze().size(0) for i in bert_encoding])
        input_ids = []
        attention_mask = []
        for i in bert_encoding:
            input_id = i['input_ids'].squeeze()
            mask = i['attention_mask'].squeeze()
            zeros = torch.zeros(length_max - input_id.size(0))
            padded = torch.cat([input_id.long(), zeros.long()])
            input_ids.append(padded)
            padded = torch.cat([mask.long(), zeros.long()])
            attention_mask.append(padded)
        input_ids = torch.stack(input_ids, dim=0).long().to(device)
        attention_mask = torch.stack(attention_mask, dim=0).long().to(device)
        bert_output = self.bert_rnn(input_ids, attention_mask=attention_mask)[0].transpose(0, 1)

        problem_output = bert_output.mean(0)
        # pade_outputs = pade_outputs[:, :, :self.hidden_size] + pade_outputs[:, :, self.hidden_size:]  # S x B x H
        return bert_output, problem_output

    def evaluate(self, input_seqs, input_lengths, bert_encoding):
        # 从输入张量获取设备
        input_ids = bert_encoding['input_ids'].long()
        device = input_ids.device  # 关键：获取当前设备
        input_ids = bert_encoding['input_ids'].long().to(device)
        attention_mask = bert_encoding['attention_mask'].long().to(device)
        bert_output = self.bert_rnn(input_ids, attention_mask=attention_mask)[0].transpose(0, 1)  # S x B x E
        problem_output = bert_output.mean(0)

        return bert_output, problem_output  # seq_len, batch_size, H(768)

class EncoderSeq(nn.Module):
    def __init__(self, input_size, embedding_size, hidden_size, n_layers=2, dropout=0.5):
        super(EncoderSeq, self).__init__()

        self.hidden_size = hidden_size
        #self.bert_rnn = BertModel.from_pretrained("hfl/chinese-bert-wwm-ext")
        self.bert_rnn = BertModel.from_pretrained("./chinese-bert-wwm-ext")

        # === [新增] 替换 Attention 层 ===
        self._replace_attention_layers(self.bert_rnn)

        # === [新增] 替换 Embedding 层 ===
        self._replace_embedding_layer(self.bert_rnn)

    # === [新增] 递归替换辅助函数 ===
    def _replace_attention_layers(self, module):
        for name, child in module.named_children():
            # 判断是否为 BERT 的 SelfAttention 层
            if "BertSelfAttention" in str(type(child)):
                 # 获取配置
                config = child.query.config if hasattr(child, 'query') else child.self.query.config

                # 实例化我们自定义的 TableSelfAttention
                new_attn = TableSelfAttention(config)

                # [关键] 复制预训练权重
                new_attn.query.weight = child.query.weight
                new_attn.query.bias = child.query.bias
                new_attn.key.weight = child.key.weight
                new_attn.key.bias = child.key.bias
                new_attn.value.weight = child.value.weight
                new_attn.value.bias = child.value.bias

                # 替换原模块
                setattr(module, name, new_attn)
            else:
                # 递归查找子模块
                self._replace_attention_layers(child)

    # === [新增] 替换 Embedding 辅助函数 ===
    def _replace_embedding_layer(self, module):
        # 获取原有配置
        config = module.config
        # 实例化自定义 Embedding
        new_embeddings = TableBertEmbeddings(config)

        # 复制原有权重 (Word, Position, Token_Type)
        new_embeddings.word_embeddings.weight = module.embeddings.word_embeddings.weight
        new_embeddings.position_embeddings.weight = module.embeddings.position_embeddings.weight
        new_embeddings.token_type_embeddings.weight = module.embeddings.token_type_embeddings.weight
        new_embeddings.LayerNorm.weight = module.embeddings.LayerNorm.weight
        new_embeddings.LayerNorm.bias = module.embeddings.LayerNorm.bias

        # 替换 BERT 中的 embeddings 模块
        module.embeddings = new_embeddings

    def forward(self, input_seqs, input_lengths, bert_encoding, hidden=None):
        # 从输入张量获取设备
        input_ids = bert_encoding['input_ids'].long()
        device = input_ids.device  # 关键：获取当前设备
        # Note: we run this all at once (over multiple batches of multiple sequences)
        length_max = max([i['input_ids'].squeeze().size(0) for i in bert_encoding])
        input_ids = []
        attention_mask = []

        # === [新增] 收集 Relation IDs ===
        relation_ids_list = []
        row_ids_list = []
        col_ids_list = []
        position_ids_list = []  # <--- [New] 存储位置编码
        # === [新增] segment_ids (token_type_ids) list ===
        token_type_ids_list = []

        for i in bert_encoding:
            input_id = i['input_ids'].squeeze()
            mask = i['attention_mask'].squeeze()

            # === [新增] 处理 Row/Col IDs ===
            # pre_data.py 已经生成了 row_ids 和 col_ids，直接获取并 pad
            r_id = i['row_ids'].squeeze()
            c_id = i['col_ids'].squeeze()

            zeros = torch.zeros(length_max - input_id.size(0))

            padded_row = torch.cat([r_id.long(), zeros.long()])
            row_ids_list.append(padded_row)

            padded_col = torch.cat([c_id.long(), zeros.long()])
            col_ids_list.append(padded_col)
            # ==============================

            # === [新增] 获取该样本的关系矩阵 ===
            # 注意：这要求 pre_data.py 已经正确放入了 'relative_relation_ids'
            # 形状应为 (1, Seq, Seq) 或 (Seq, Seq)
            if 'relative_relation_ids' in i:
                rel = i['relative_relation_ids'].squeeze()  # (Seq, Seq)
                # Pad relation matrix (填充至当前 batch 的最大长度)
                curr_len = rel.size(0)
                padded_rel = torch.zeros((length_max, length_max), dtype=torch.long)
                padded_rel[:curr_len, :curr_len] = rel
                relation_ids_list.append(padded_rel)
            else:
                # 如果没有关系矩阵(例如纯文本数据)，填全0 (关系ID=0代表无特殊关系)
                relation_ids_list.append(torch.zeros((length_max, length_max), dtype=torch.long))

            # 3. === [新增] Position IDs 处理 ===
            # 这里的 'position_ids' 来自 pre_data.py 中修改后的逻辑
            if 'position_ids' in i:
                p_id = i['position_ids'].squeeze()
                # 补 0 (Padding 部分的位置 ID 通常设为 0，因为会被 Mask 掉，不影响)
                padded_pos = torch.cat([p_id.long(), zeros.long()])
                position_ids_list.append(padded_pos)
            else:
                # 兼容旧数据：如果没有 position_ids，生成默认的 (0, 1, 2, ...)
                # 这保证了代码的健壮性
                default_pos = torch.arange(length_max, dtype=torch.long)[:input_id.size(0)]
                padded_pos = torch.cat([default_pos, zeros.long()])
                position_ids_list.append(padded_pos)
            # ================================

            # === [新增] 处理 Segment IDs ===
            # pre_data.py 中生成的键名为 'segment_ids'
            if 'segment_ids' in i:
                seg_id = i['segment_ids'].squeeze()
                zeros = torch.zeros(length_max - input_id.size(0))
                # Padding 部分通常填 0
                padded_seg = torch.cat([seg_id.long(), zeros.long()])
                token_type_ids_list.append(padded_seg)
            else:
                # 兼容性处理：如果没有，默认全 0
                zeros = torch.zeros(length_max)
                token_type_ids_list.append(zeros.long())
            # ==============================

            zeros = torch.zeros(length_max - input_id.size(0))
            padded = torch.cat([input_id.long(), zeros.long()])
            input_ids.append(padded)
            padded = torch.cat([mask.long(), zeros.long()])
            attention_mask.append(padded)
        input_ids = torch.stack(input_ids,dim = 0).long().to(device)
        attention_mask = torch.stack(attention_mask,dim = 0).long().to(device)

        # === [新增] Stack Position IDs ===
        position_ids = torch.stack(position_ids_list, dim=0).long().to(device)

        # === [新增] Stack Segment IDs ===
        token_type_ids = torch.stack(token_type_ids_list, dim=0).long().to(device)

        # === [新增] 将 Relation IDs 放入全局存储 ===
        if len(relation_ids_list) > 0:
            relation_ids_tensor = torch.stack(relation_ids_list, dim=0).long().to(device)
            GlobalRelationStorage.relation_ids = relation_ids_tensor
            GlobalRelationStorage.row_ids = torch.stack(row_ids_list, dim=0).long().to(device)
            GlobalRelationStorage.col_ids = torch.stack(col_ids_list, dim=0).long().to(device)
        else:
            GlobalRelationStorage.relation_ids = None
            GlobalRelationStorage.row_ids = None
            GlobalRelationStorage.col_ids = None

        # === [修改] 调用 BERT，显式传入 position_ids ===
        # BertModel 的 forward 函数签名支持 position_ids 参数
        # 传入后，它会覆盖 BERT 默认生成的 (0, 1, 2...) 全局编码
        bert_output = self.bert_rnn(
            input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,  # <--- 关键修改
            token_type_ids = token_type_ids
        )[0].transpose(0, 1)

        # === [新增] 清理全局存储 (防止显存泄漏或污染) ===
        GlobalRelationStorage.relation_ids = None
        GlobalRelationStorage.row_ids = None
        GlobalRelationStorage.col_ids = None

        tokenizer = BertTokenizer.from_pretrained("./chinese-bert-wwm-ext")
        # 获取 [MASK] token 的 ID (BERT一般是103，建议从外部传入或写死)
        MASK_ID = tokenizer.mask_token_id
        # input_ids = bert_encoding['input_ids'].to(device)  # (Batch, Seq)

        problem_output_global = bert_output.mean(0)

        # 2. [创新] 提取 Mask Focus Vector
        # 找到每个 batch 中 mask 的位置
        mask_indices = (input_ids == MASK_ID).nonzero(as_tuple=False)

        # 初始化一个 mask_vector，默认为 0
        mask_focus_vector = torch.zeros_like(problem_output_global)

        if mask_indices.size(0) > 0:
            # 这里的逻辑处理稍微复杂，因为一个batch里有的有mask有的没有
            # 且bert_output是 (Seq, Batch, Hidden)

            # 这种写法假设每个样本最多一个 MASK
            for idx in range(mask_indices.size(0)):
                batch_idx = mask_indices[idx, 0]
                seq_idx = mask_indices[idx, 1]
                # 从 bert_output 提取: bert_output[seq_idx, batch_idx, :]
                mask_focus_vector[batch_idx] = bert_output[seq_idx, batch_idx, :]

        # 3. 融合策略 (Fusion Strategy)
        # 可以是相加，也可以是拼接后过一个 Linear
        # 这里采用简单的加权融合，作为一种 Residual 连接
        problem_output = problem_output_global + mask_focus_vector

        #pade_outputs = pade_outputs[:, :, :self.hidden_size] + pade_outputs[:, :, self.hidden_size:]  # S x B x H
        return bert_output, problem_output
    def evaluate(self, input_seqs, input_lengths, bert_encoding):
        # 从输入张量获取设备
        input_ids = bert_encoding['input_ids'].long()
        device = input_ids.device  # 关键：获取当前设备
        input_ids = bert_encoding['input_ids'].long().to(device)
        attention_mask = bert_encoding['attention_mask'].long().to(device)

        # === [新增] 注入 Row/Col IDs ===
        if 'row_ids' in bert_encoding and 'col_ids' in bert_encoding:
            GlobalRelationStorage.row_ids = bert_encoding['row_ids'].long().to(device)
            GlobalRelationStorage.col_ids = bert_encoding['col_ids'].long().to(device)
        else:
            GlobalRelationStorage.row_ids = None
            GlobalRelationStorage.col_ids = None

        # === [新增] 处理 Evaluate 阶段的关系矩阵 ===
        # 逻辑与 forward 相同，存入全局变量
        length_max = input_ids.size(1)

        # 检查是否包含关系矩阵
        if 'relative_relation_ids' in bert_encoding:
            # 如果是 batch 形式 (B, S, S)
            if bert_encoding['relative_relation_ids'].dim() == 3:
                relation_ids = bert_encoding['relative_relation_ids'].long().to(device)
            else:
                # 如果是 list (在某些 dataloader 实现中)
                # 这里假设传入的是已经 stack 好的 Tensor
                relation_ids = bert_encoding['relative_relation_ids'].long().to(device)

            GlobalRelationStorage.relation_ids = relation_ids
        else:
            GlobalRelationStorage.relation_ids = None

        # 3. === [新增] 处理 Position IDs ===
        # 检查 batch 中是否包含 position_ids
        if 'position_ids' in bert_encoding:
            position_ids = bert_encoding['position_ids'].long().to(device)
        else:
            # Fallback: 如果没有，让 BERT 自己生成 (None)
            position_ids = None

        # 4. === [新增] 处理 Segment IDs ===
        if 'segment_ids' in bert_encoding:
            token_type_ids = bert_encoding['segment_ids'].long().to(device)
        else:
            token_type_ids = None  # 让 BERT 默认为 0

        # 4. === [修改] 调用 BERT ===
        bert_output = self.bert_rnn(
            input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,# <--- 关键修改
            token_type_ids=token_type_ids  # <--- 本次新增
        )[0].transpose(0, 1)

        # === [新增] 清理 ===
        GlobalRelationStorage.relation_ids = None
        GlobalRelationStorage.row_ids = None
        GlobalRelationStorage.col_ids = None

        tokenizer = BertTokenizer.from_pretrained("./chinese-bert-wwm-ext")
        # 获取 [MASK] token 的 ID (BERT一般是103，建议从外部传入或写死)
        MASK_ID = tokenizer.mask_token_id
        # input_ids = bert_encoding['input_ids'].to(device)  # (Batch, Seq)

        problem_output_global = bert_output.mean(0)

        # 2. [创新] 提取 Mask Focus Vector
        # 找到每个 batch 中 mask 的位置
        mask_indices = (input_ids == MASK_ID).nonzero(as_tuple=False)

        # 初始化一个 mask_vector，默认为 0
        mask_focus_vector = torch.zeros_like(problem_output_global)

        if mask_indices.size(0) > 0:
            # 这里的逻辑处理稍微复杂，因为一个batch里有的有mask有的没有
            # 且bert_output是 (Seq, Batch, Hidden)

            # 这种写法假设每个样本最多一个 MASK
            for idx in range(mask_indices.size(0)):
                batch_idx = mask_indices[idx, 0]
                seq_idx = mask_indices[idx, 1]
                # 从 bert_output 提取: bert_output[seq_idx, batch_idx, :]
                mask_focus_vector[batch_idx] = bert_output[seq_idx, batch_idx, :]

        # 3. 融合策略 (Fusion Strategy)
        # 可以是相加，也可以是拼接后过一个 Linear
        # 这里采用简单的加权融合，作为一种 Residual 连接
        problem_output = problem_output_global + mask_focus_vector
        
        return bert_output, problem_output #seq_len, batch_size, H(768)

class Prediction(nn.Module):
    # a seq2tree decoder with Problem aware dynamic encoding

    def __init__(self, hidden_size, op_nums, input_size, dropout=0.5):
        super(Prediction, self).__init__()

        # Keep for reference
        self.hidden_size = hidden_size
        self.input_size = input_size
        self.op_nums = op_nums

        # Define layers
        self.dropout = nn.Dropout(dropout)

        self.embedding_weight = nn.Parameter(torch.randn(1, input_size, hidden_size))

        # for Computational symbols and Generated numbers
        self.concat_l = nn.Linear(hidden_size, hidden_size)
        self.concat_r = nn.Linear(hidden_size * 2, hidden_size)
        self.concat_lg = nn.Linear(hidden_size, hidden_size)
        self.concat_rg = nn.Linear(hidden_size * 2, hidden_size)

        self.ops = nn.Linear(hidden_size * 2, op_nums)

        self.attn = TreeAttn(hidden_size, hidden_size)
        self.score = Score(hidden_size * 2, hidden_size)

    def forward(self, node_stacks, left_childs, encoder_outputs, num_pades, padding_hidden, seq_mask, mask_nums):
        current_embeddings = []

        for st in node_stacks:
            if len(st) == 0:
                current_embeddings.append(padding_hidden)
            else:
                current_node = st[-1]
                current_embeddings.append(current_node.embedding)

        current_node_temp = []
        for l, c in zip(left_childs, current_embeddings):
            if l is None:
                c = self.dropout(c)
                g = torch.tanh(self.concat_l(c))
                t = torch.sigmoid(self.concat_lg(c))
                current_node_temp.append(g * t)
            else:
                ld = self.dropout(l)
                c = self.dropout(c)
                g = torch.tanh(self.concat_r(torch.cat((ld, c), 1)))
                t = torch.sigmoid(self.concat_rg(torch.cat((ld, c), 1)))
                current_node_temp.append(g * t)

        current_node = torch.stack(current_node_temp)

        current_embeddings = self.dropout(current_node)

        current_attn = self.attn(current_embeddings.transpose(0, 1), encoder_outputs, seq_mask) #seq_len, batch_size, 768
        current_context = current_attn.bmm(encoder_outputs.transpose(0, 1))  # B x 1 x N

        # the information to get the current quantity
        batch_size = current_embeddings.size(0)
        # predict the output (this node corresponding to output(number or operator)) with PADE

        repeat_dims = [1] * self.embedding_weight.dim()
        repeat_dims[0] = batch_size
        embedding_weight = self.embedding_weight.repeat(*repeat_dims)  # B x input_size x N
        embedding_weight = torch.cat((embedding_weight, num_pades), dim=1)  # B x O x N

        leaf_input = torch.cat((current_node, current_context), 2)
        leaf_input = leaf_input.squeeze(1)
        leaf_input = self.dropout(leaf_input)

        # p_leaf = nn.functional.softmax(self.is_leaf(leaf_input), 1)
        # max pooling the embedding_weight
        embedding_weight_ = self.dropout(embedding_weight)
        num_score = self.score(leaf_input.unsqueeze(1), embedding_weight_, mask_nums)

        # num_score = nn.functional.softmax(num_score, 1)

        op = self.ops(leaf_input)

        # return p_leaf, num_score, op, current_embeddings, current_attn

        return num_score, op, current_node, current_context, embedding_weight


class GenerateNode(nn.Module):
    def __init__(self, hidden_size, op_nums, embedding_size, dropout=0.5):
        super(GenerateNode, self).__init__()

        self.embedding_size = embedding_size
        self.hidden_size = hidden_size

        self.embeddings = nn.Embedding(op_nums, embedding_size)
        self.em_dropout = nn.Dropout(dropout)
        self.generate_l = nn.Linear(hidden_size * 2 + embedding_size, hidden_size)
        self.generate_r = nn.Linear(hidden_size * 2 + embedding_size, hidden_size)
        self.generate_lg = nn.Linear(hidden_size * 2 + embedding_size, hidden_size)
        self.generate_rg = nn.Linear(hidden_size * 2 + embedding_size, hidden_size)

    def forward(self, node_embedding, node_label, current_context):
        node_label_ = self.embeddings(node_label)
        node_label = self.em_dropout(node_label_)
        node_embedding = node_embedding.squeeze(1)
        current_context = current_context.squeeze(1)
        node_embedding = self.em_dropout(node_embedding)
        current_context = self.em_dropout(current_context)

        l_child = torch.tanh(self.generate_l(torch.cat((node_embedding, current_context, node_label), 1)))
        l_child_g = torch.sigmoid(self.generate_lg(torch.cat((node_embedding, current_context, node_label), 1)))
        r_child = torch.tanh(self.generate_r(torch.cat((node_embedding, current_context, node_label), 1)))
        r_child_g = torch.sigmoid(self.generate_rg(torch.cat((node_embedding, current_context, node_label), 1)))
        l_child = l_child * l_child_g
        r_child = r_child * r_child_g
        return l_child, r_child, node_label_


class Merge(nn.Module):
    def __init__(self, hidden_size, embedding_size, dropout=0.5):
        super(Merge, self).__init__()

        self.embedding_size = embedding_size
        self.hidden_size = hidden_size

        self.em_dropout = nn.Dropout(dropout)
        self.merge = nn.Linear(hidden_size * 2 + embedding_size, hidden_size)
        self.merge_g = nn.Linear(hidden_size * 2 + embedding_size, hidden_size)

    def forward(self, node_embedding, sub_tree_1, sub_tree_2):
        sub_tree_1 = self.em_dropout(sub_tree_1)
        sub_tree_2 = self.em_dropout(sub_tree_2)
        node_embedding = self.em_dropout(node_embedding)

        sub_tree = torch.tanh(self.merge(torch.cat((node_embedding, sub_tree_1, sub_tree_2), 1)))
        sub_tree_g = torch.sigmoid(self.merge_g(torch.cat((node_embedding, sub_tree_1, sub_tree_2), 1)))
        sub_tree = sub_tree * sub_tree_g
        return sub_tree
