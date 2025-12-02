import numpy as np
import torch


class PointWiseFeedForward(torch.nn.Module):
    def __init__(self, hidden_units, dropout_rate):

        super(PointWiseFeedForward, self).__init__()

        self.conv1 = torch.nn.Conv1d(hidden_units, hidden_units, kernel_size=1)
        self.dropout1 = torch.nn.Dropout(p=dropout_rate)
        self.relu = torch.nn.ReLU()
        self.conv2 = torch.nn.Conv1d(hidden_units, hidden_units, kernel_size=1)
        self.dropout2 = torch.nn.Dropout(p=dropout_rate)

    def forward(self, inputs):
        outputs = self.dropout2(self.conv2(self.relu(self.dropout1(self.conv1(inputs.transpose(-1, -2))))))
        outputs = outputs.transpose(-1, -2) # as Conv1D requires (N, C, Length)
        outputs += inputs
        return outputs


class SASRec(torch.nn.Module):
    def __init__(self, user_num, item_num, args):
        super(SASRec, self).__init__()

        self.user_num = user_num
        self.item_num = item_num
        self.dev = args.device

        # args.hidden_units 是每个嵌入向量的维度。
        # padding_idx=0 表示索引为 0 的嵌入向量将被初始化为全零向量，在处理序列时可以用作填充值。
        self.item_emb = torch.nn.Embedding(self.item_num+1, args.hidden_units, padding_idx=0)
        # args.maxlen + 1 是位置嵌入层的字典大小，+1 同样可能是为了预留特殊索引。
        self.pos_emb = torch.nn.Embedding(args.maxlen+1, args.hidden_units, padding_idx=0)
        self.emb_dropout = torch.nn.Dropout(p=args.dropout_rate)

        # 创建了一个空的模块列表 self.attention_layernorms，用于存储注意力层的归一化层（LayerNorm），
        # 注释说明这些归一化层将用于自注意力机制中的查询（Q）。
        self.attention_layernorms = torch.nn.ModuleList() # to be Q for self-attention
        # 存储自注意力层。
        self.attention_layers = torch.nn.ModuleList()
        # 创建一个空的模块列表 self.forward_layernorms，用于存储前馈网络层的归一化层。
        self.forward_layernorms = torch.nn.ModuleList()
        # 创建一个空的模块列表 self.forward_layers，用于存储前馈网络层。
        self.forward_layers = torch.nn.ModuleList()

        self.last_layernorm = torch.nn.LayerNorm(args.hidden_units, eps=1e-8)

        for _ in range(args.num_blocks):
            # 创建一个新的 LayerNorm 层，用于在多头自注意力层之前对输入进行归一化。
            new_attn_layernorm = torch.nn.LayerNorm(args.hidden_units, eps=1e-8)
            self.attention_layernorms.append(new_attn_layernorm)

            # 创建一个新的多头自注意力层
            new_attn_layer =  torch.nn.MultiheadAttention(args.hidden_units,
                                                            args.num_heads,
                                                            args.dropout_rate)
            self.attention_layers.append(new_attn_layer)

            # 创建一个新的 LayerNorm 层，用于在前馈网络层之前对输入进行归一化。
            new_fwd_layernorm = torch.nn.LayerNorm(args.hidden_units, eps=1e-8)
            self.forward_layernorms.append(new_fwd_layernorm)

            # 创建一个新的 PointWiseFeedForward 层，这是一个自定义的前馈网络层。
            new_fwd_layer = PointWiseFeedForward(args.hidden_units, args.dropout_rate)
            self.forward_layers.append(new_fwd_layer)

            # self.pos_sigmoid = torch.nn.Sigmoid()
            # self.neg_sigmoid = torch.nn.Sigmoid()

    #  SASRec 类中的 log2feats 方法，其主要功能是将输入的日志序列（log_seqs）转换为特征表示（log_feats）
    def log2feats(self, log_seqs):
        seqs = self.item_emb(torch.LongTensor(log_seqs).to(self.dev))
        # 对嵌入向量进行缩放，其中 self.item_emb.embedding_dim 是嵌入向量的维度。
        seqs *= self.item_emb.embedding_dim ** 0.5

        # 生成一个二维数组 poss，给每一个序列进行位置编码。
        poss = np.tile(np.arange(1, log_seqs.shape[1] + 1), [log_seqs.shape[0], 1])

        # 将位置编码与日志序列中非零元素的掩码相乘，确保填充位置的编码为零。
        # (log_seqs != 0) 会对 log_seqs 中的每个元素进行判断，如果元素不为 0，则返回 True；如果元素为 0，则返回 False。
        # 这样就会生成一个与 log_seqs 形状相同的布尔型数组（或张量），可以将其看作一个掩码（mask），用于标记哪些位置是真实的有效元素，哪些位置是填充元素。
        # poss就是序列中有东西的位置编码
        poss *= (log_seqs != 0)
        # 将位置编码的嵌入向量添加到序列嵌入向量中。
        seqs += self.pos_emb(torch.LongTensor(poss).to(self.dev))
        seqs = self.emb_dropout(seqs)

        # tl 是序列的时间维度长度，就是序列长度
        tl = seqs.shape[1] # time dim len for enforce causality
        # 生成一个下三角矩阵，用于确保注意力机制只关注当前位置及之前的位置。
        # ~ 运算符对下三角矩阵取反，得到注意力掩码 attention_mask。
        attention_mask = ~torch.tril(torch.ones((tl, tl), dtype=torch.bool, device=self.dev))

        for i in range(len(self.attention_layers)):
            # 多头自注意力层通常期望输入的张量具有特定的维度顺序，一般要求输入的形状为 (seq_len, batch_size, embedding_dim)
            seqs = torch.transpose(seqs, 0, 1)
            # 对序列进行归一化处理，得到查询向量 Q。
            Q = self.attention_layernorms[i](seqs)
            # 调用多头自注意力层进行计算，得到输出 mha_outputs。
            mha_outputs, _ = self.attention_layers[i](Q, seqs, seqs, 
                                            attn_mask=attention_mask)
                                            # need_weights=False) this arg do not work?
            # 残差链接
            seqs = Q + mha_outputs
            # 维度转化回来
            seqs = torch.transpose(seqs, 0, 1)

            # 前向传播前归一化
            seqs = self.forward_layernorms[i](seqs)
            # 前向传播
            seqs = self.forward_layers[i](seqs)

        # 最后一层的归一化层，对序列进行归一化处理，得到最终的特征表示 log_feats。
        log_feats = self.last_layernorm(seqs) # (U, T, C) -> (U, -1, C)

        # log2feats 方法通过嵌入层、位置编码、Dropout、自注意力机制和前馈网络层等操作，将输入的日志序列转换为特征表示。
        return log_feats


    def forward(self, user_ids, log_seqs, pos_seqs, neg_seqs): # for training
        # 调用 log2feats 方法将用户的历史行为序列 log_seqs 转换为特征表示 log_feats
        log_feats = self.log2feats(log_seqs) # user_ids hasn't been used yet
        # pos_embs 和 neg_embs 分别是正样本和负样本的嵌入向量。
        pos_embs = self.item_emb(torch.LongTensor(pos_seqs).to(self.dev))
        neg_embs = self.item_emb(torch.LongTensor(neg_seqs).to(self.dev))

        # 分别计算用户历史行为特征表示与正样本嵌入向量、负样本嵌入向量的逐元素乘积。
        # 对逐元素乘积的结果在最后一个维度上进行求和，得到正样本和负样本的logits。logits可以理解为模型对正样本和负样本的预测得分。
        pos_logits = (log_feats * pos_embs).sum(dim=-1)
        neg_logits = (log_feats * neg_embs).sum(dim=-1)

        # pos_pred = self.pos_sigmoid(pos_logits)
        # neg_pred = self.neg_sigmoid(neg_logits)
        # 返回正样本和负样本的 logits，用于后续的损失计算和模型训练。
        return pos_logits, neg_logits # pos_pred, neg_pred

    #   item_indices：需要预测的物品的索引列表，用于确定模型需要预测的物品。
    def predict(self, user_ids, log_seqs, item_indices): # for inference
        # 调用 log2feats 方法将用户的历史行为序列 log_seqs 转换为特征表示 log_feats。(U,T,C)
        log_feats = self.log2feats(log_seqs) # user_ids hasn't been used yet

        # 表示只取每个用户历史行为序列的最后一个时间步的特征，得到一个二维张量 final_feat，形状为 (U, C)
        final_feat = log_feats[:, -1, :] # only use last QKV classifier, a waste

        # self.item_emb 是一个嵌入层，用于将物品 ID 转换为嵌入向量。
        item_embs = self.item_emb(torch.LongTensor(item_indices).to(self.dev)) # (U, I, C)

        # final_feat.unsqueeze(-1) 将 final_feat 张量的最后一个维度扩展一维，形状变为 (U, C, 1)。
        # item_embs.matmul(final_feat.unsqueeze(-1)) 计算物品嵌入向量与用户最后一个时间步特征向量的矩阵乘法，得到形状为 (U, I, 1) 的张量。
        # 根据矩阵乘法的规则，(I, C) 乘以 (C, 1) 得到的结果形状为 (I, 1)。
        # .squeeze(-1) 去除最后一个维度，得到形状为 (U, I) 的张量 logits，表示用户对每个物品的预测得分。
        logits = item_embs.matmul(final_feat.unsqueeze(-1)).squeeze(-1) # (U,I)

        # 将对预测得分 logits 应用 Sigmoid 激活函数，将得分压缩到 0 到 1 之间，得到预测概率 preds。
        # preds = self.pos_sigmoid(logits) # rank same item list for different users

        # 返回用户对每个物品的预测得分 logits，形状为 (U, I)，其中 U 是用户数量，I 是物品数量。
        return logits # preds # (U, I)
