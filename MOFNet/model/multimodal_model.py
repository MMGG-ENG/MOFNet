import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GINConv, global_add_pool
import math


class GINEncoder(nn.Module):
    """轻量 2D 分子图编码器（输出维度小）"""
    def __init__(self, in_dim, hidden_dim, out_dim, num_layers=2):
        super().__init__()
        self.convs = nn.ModuleList()
        self.bns = nn.ModuleList()
        for i in range(num_layers):
            mlp = nn.Sequential(
                nn.Linear(in_dim if i == 0 else hidden_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim)
            )
            conv = GINConv(mlp, train_eps=True)
            self.convs.append(conv)
            self.bns.append(nn.BatchNorm1d(hidden_dim))
        self.out_mlp = nn.Linear(hidden_dim, out_dim)

    def forward(self, data):
        x, edge_index, batch = data.x, data.edge_index, data.batch
        for i, conv in enumerate(self.convs):
            x = conv(x, edge_index)
            x = self.bns[i](x)
            x = F.relu(x)
        x = global_add_pool(x, batch)
        x = self.out_mlp(x)
        return x


class PointCloudEncoder(nn.Module):
    """极轻 3D 点云编码器（输出维度小）"""
    def __init__(self, in_dim=3, hidden_dim=16, out_dim=8):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, out_dim)
        )

    def forward(self, pos, batch):
        atom_feat = self.mlp(pos)
        pooled = global_add_pool(atom_feat, batch)
        return pooled


class ConformerAttention(nn.Module):
    """构象集合注意力融合（K个构象 -> 单个向量）"""
    def __init__(self, feat_dim):
        super().__init__()
        self.query = nn.Parameter(torch.randn(1, 1, feat_dim))

    def forward(self, conformer_feats):  # (B, K, feat_dim)
        scores = torch.matmul(self.query, conformer_feats.transpose(1, 2)).squeeze(1)
        weights = F.softmax(scores / math.sqrt(self.query.size(-1)))
        return (weights.unsqueeze(-1) * conformer_feats).sum(dim=1)


class SMILESEncoder(nn.Module):
    """轻量 1D Transformer 编码器（输出维度小）"""
    def __init__(self, vocab_size=100, embed_dim=64, hidden_dim=32, num_layers=2, num_heads=2, out_dim=16):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, embed_dim)
        self.pos_enc = PositionalEncoding(embed_dim)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim, nhead=num_heads, dim_feedforward=hidden_dim*4, dropout=0.2, batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers)
        self.proj = nn.Linear(embed_dim, out_dim)

    def forward(self, tokens):
        x = self.embed(tokens) * math.sqrt(self.embed.weight.size(-1))
        x = self.pos_enc(x)
        x = self.transformer(x)
        x = x.mean(dim=1)          # (B, embed_dim)
        return self.proj(x)        # (B, out_dim)


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=256):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe.unsqueeze(0))

    def forward(self, x):
        return x + self.pe[:, :x.size(1), :]


class InvertibleCrossAttention(nn.Module):
    """
    简化的 ICA 层（保留交叉注意力核心，不强制可逆）
    输入 X1, X2 (B, d)，使用 X1 的 Q/K 去更新 X2
    """
    def __init__(self, d_model, num_heads=1, dropout=0.1):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.scale = (d_model // num_heads) ** -0.5

        self.wq = nn.Linear(d_model, d_model)
        self.wk = nn.Linear(d_model, d_model)
        self.wv = nn.Linear(d_model, d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x1, x2):
        # 统一 shape: (B, 1, d)
        if x1.dim() == 2:
            x1 = x1.unsqueeze(1)
        if x2.dim() == 2:
            x2 = x2.unsqueeze(1)

        B, L1, _ = x1.shape
        _, L2, _ = x2.shape

        # 多头注意力
        Q = self.wq(x1).view(B, L1, self.num_heads, -1).transpose(1, 2)
        K = self.wk(x1).view(B, L1, self.num_heads, -1).transpose(1, 2)
        V = self.wv(x2).view(B, L2, self.num_heads, -1).transpose(1, 2)

        attn = torch.matmul(Q, K.transpose(-2, -1)) * self.scale
        attn = F.softmax(attn, dim=-1)
        attn = self.dropout(attn)

        out = torch.matmul(attn, V)                     # (B, heads, L1, head_dim)
        out = out.transpose(1, 2).contiguous().view(B, L1, -1)
        out = self.proj(out)                            # (B, L1, d)
        return out.squeeze(1)                           # (B, d)


class MANGOFusion(nn.Module):
    """
    多模态融合模块，模仿 MANGO 的多层 ICA + 多种分区策略
    输入：三个模态的特征向量 (B, dim)
    输出：融合后的特征向量 (B, fused_dim)
    """
    def __init__(self, dim_mol, dim_behav, dim_breath, fused_dim=256, num_layers=3, num_heads=1, dropout=0.1):
        super().__init__()
        # 投影到统一维度
        self.proj_mol = nn.Linear(dim_mol, fused_dim)
        self.proj_behav = nn.Linear(dim_behav, fused_dim)
        self.proj_breath = nn.Linear(dim_breath, fused_dim)

        # 多层 ICA
        self.ica_layers = nn.ModuleList([
            InvertibleCrossAttention(fused_dim, num_heads, dropout) for _ in range(num_layers)
        ])

        # 最终输出投影（将三个增强后的特征融合）
        self.output_proj = nn.Sequential(
            nn.Linear(fused_dim * 3, fused_dim),
            nn.LayerNorm(fused_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )

    def forward(self, mol_feat, behav_feat, breath_feat):
        # 1. 投影到统一维度
        mol = self.proj_mol(mol_feat)          # (B, fused_dim)
        behav = self.proj_behav(behav_feat)
        breath = self.proj_breath(breath_feat)

        # 2. 多层 ICA，每层使用不同的分区模式
        # 模式0: (mol) vs (behav+breath)   -> 用分子信息增强行为+呼吸
        # 模式1: (behav) vs (mol+breath)   -> 用行为信息增强分子+呼吸
        # 模式2: (breath) vs (mol+behav)   -> 用呼吸信息增强分子+行为
        for i, ica in enumerate(self.ica_layers):
            mode = i % 3
            if mode == 0:
                x1 = mol
                x2 = behav + breath          # 简单相加作为组合模态
                updated = ica(x1, x2)         # (B, fused_dim)
                # 将更新量分配到两个模态（各一半）
                behav = behav + 0.5 * updated
                breath = breath + 0.5 * updated
            elif mode == 1:
                x1 = behav
                x2 = mol + breath
                updated = ica(x1, x2)
                mol = mol + 0.5 * updated
                breath = breath + 0.5 * updated
            else:
                x1 = breath
                x2 = mol + behav
                updated = ica(x1, x2)
                mol = mol + 0.5 * updated
                behav = behav + 0.5 * updated

        # 3. 最终融合：拼接三个增强后的特征并投影
        fused = torch.cat([mol, behav, breath], dim=1)   # (B, fused_dim*3)
        output = self.output_proj(fused)                 # (B, fused_dim)
        return output


class MultiModalModel(nn.Module):
    """
    两级融合多模态模型，支持消融实验（可禁用任意模态）
    """
    def __init__(self, config, behav_input_dim, n_voxels, breath_feat_dim, smiles_vocab_size=100,
                 disable_mol=False, disable_behav=False, disable_breath=False):
        super().__init__()
        self.disable_mol = disable_mol
        self.disable_behav = disable_behav
        self.disable_breath = disable_breath
        p = config.mm_dl_params

        # ========== 分子模态（1D+2D+3D） ==========
        if not self.disable_mol:
            # 1D SMILES
            self.smiles_encoder = SMILESEncoder(
                vocab_size=smiles_vocab_size,
                embed_dim=p['smiles_embed_dim'],
                hidden_dim=p['smiles_hidden_dim'],
                num_layers=p['smiles_num_layers'],
                num_heads=p['smiles_num_heads'],
                out_dim=p['smiles_out_dim']
            )
            # 2D 图
            self.gin_encoder = GINEncoder(
                in_dim=p['atom_feat_dim'],
                hidden_dim=p['gin_hidden_dim'],
                out_dim=p['gin_out_dim'],
                num_layers=p['gin_num_layers']
            )
            # 3D 点云
            self.point_encoder = PointCloudEncoder(
                in_dim=3,
                hidden_dim=p['point_hidden_dim'],
                out_dim=p['point_out_dim']
            )
            self.conformer_attn = ConformerAttention(feat_dim=p['point_out_dim'])

            # 第一级分子内融合
            unify_dim = p['fusion_unify_dim']
            self.proj_1d = nn.Linear(p['smiles_out_dim'], unify_dim)
            self.proj_2d = nn.Linear(p['gin_out_dim'], unify_dim)
            self.proj_3d = nn.Linear(p['point_out_dim'], unify_dim)

            self.cross_attn_12 = nn.MultiheadAttention(unify_dim, num_heads=1, dropout=p['dropout'], batch_first=True)
            self.cross_attn_13 = nn.MultiheadAttention(unify_dim, num_heads=1, dropout=p['dropout'], batch_first=True)
            self.cross_attn_23 = nn.MultiheadAttention(unify_dim, num_heads=1, dropout=p['dropout'], batch_first=True)

            self.mol_fusion_mlp = nn.Sequential(
                nn.Linear(unify_dim * 3, p['mol_fusion_hidden']),
                nn.ReLU(),
                nn.Dropout(p['dropout']),
                nn.Linear(p['mol_fusion_hidden'], p['mol_fusion_out'])
            )
            self.mol_out_dim = p['mol_fusion_out']
        else:
            self.mol_out_dim = 0

        # ========== 行为模态 ==========
        if not self.disable_behav:
            self.behav_encoder = nn.Sequential(
                nn.Linear(behav_input_dim, p['behav_hidden_dim']),
                nn.ReLU(),
                nn.Dropout(p['dropout']),
                nn.Linear(p['behav_hidden_dim'], p['behav_out_dim'])
            )
            self.behav_out_dim = p['behav_out_dim']
        else:
            self.behav_out_dim = 0

        # ========== 呼吸模态 ==========
        if not self.disable_breath:
            self.breath_encoder = nn.Sequential(
                nn.Linear(breath_feat_dim, p['breath_hidden_dim']),
                nn.ReLU(),
                nn.Dropout(p['dropout']),
                nn.Linear(p['breath_hidden_dim'], p['breath_out_dim'])
            )
            self.breath_out_dim = p['breath_out_dim']
        else:
            self.breath_out_dim = 0

        # ========== 第二级融合（根据启用的模态数量选择策略） ==========
        active_mods = []
        if not self.disable_mol:
            active_mods.append(('mol', self.mol_out_dim))
        if not self.disable_behav:
            active_mods.append(('behav', self.behav_out_dim))
        if not self.disable_breath:
            active_mods.append(('breath', self.breath_out_dim))
        n_active = len(active_mods)

        if n_active == 3:
            # 完整模型：使用 MANGO 融合
            self.mango_fusion = MANGOFusion(
                dim_mol=self.mol_out_dim,
                dim_behav=self.behav_out_dim,
                dim_breath=self.breath_out_dim,
                fused_dim=p['mango_fused_dim'],
                num_layers=p.get('mango_num_layers', 3),
                num_heads=p.get('mango_num_heads', 1),
                dropout=p['dropout']
            )
            fusion_out_dim = p['mango_fused_dim']
        elif n_active == 2:
            # 两个模态：简单拼接 + MLP
            total_dim = sum(dim for _, dim in active_mods)
            self.simple_fusion = nn.Sequential(
                nn.Linear(total_dim, p['mango_fused_dim']),
                nn.ReLU(),
                nn.Dropout(p['dropout'])
            )
            fusion_out_dim = p['mango_fused_dim']
        elif n_active == 1:
            # 单个模态：直接输出特征
            fusion_out_dim = active_mods[0][1]
            self.simple_fusion = None   # 标记不使用融合
        else:
            raise ValueError("At least one modality must be enabled")

        # ========== 回归头 ==========
        layers = []
        prev_dim = fusion_out_dim
        for h_dim in p['fusion_hidden_dims']:
            layers.append(nn.Linear(prev_dim, h_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(p['dropout']))
            prev_dim = h_dim
        layers.append(nn.Linear(prev_dim, n_voxels))
        self.regressor = nn.Sequential(*layers)

    def forward(self, graph_data, pos_data, behav_data, smiles_tokens, breath_feat, conformer_list=None):
        batch_size = behav_data.size(0)
        device = behav_data.device

        # ---------- 分子模态 ----------
        if not self.disable_mol:
            # 1D
            z1d = self.smiles_encoder(smiles_tokens)          # (B, smiles_out)
            # 2D
            z2d = self.gin_encoder(graph_data)                # (B, gin_out)
            # 3D（支持构象集合）
            if conformer_list is not None:
                z3d_list = []
                for i in range(batch_size):
                    conformers = conformer_list[i]   # (K, n_atoms, 3)
                    K = conformers.size(0)
                    feats = []
                    for k in range(K):
                        pos_k = conformers[k]
                        batch_idx = torch.zeros(pos_k.size(0), dtype=torch.long, device=device)
                        z_k = self.point_encoder(pos_k, batch_idx)
                        feats.append(z_k)
                    z3d_i = torch.stack(feats, dim=0)      # (K, point_out)
                    z3d_list.append(z3d_i)
                z3d = torch.stack(z3d_list, dim=0)         # (B, K, point_out)
                z3d = self.conformer_attn(z3d)             # (B, point_out)
            else:
                z3d = self.point_encoder(pos_data.pos, pos_data.batch)

            # 第一级分子内融合
            h1 = self.proj_1d(z1d)
            h2 = self.proj_2d(z2d)
            h3 = self.proj_3d(z3d)

            attn12, _ = self.cross_attn_12(h1.unsqueeze(1), h2.unsqueeze(1), h2.unsqueeze(1))
            attn13, _ = self.cross_attn_13(h1.unsqueeze(1), h3.unsqueeze(1), h3.unsqueeze(1))
            h1_enhanced = h1 + attn12.squeeze(1) + attn13.squeeze(1)

            attn23, _ = self.cross_attn_23(h2.unsqueeze(1), h3.unsqueeze(1), h3.unsqueeze(1))
            h2_enhanced = h2 + attn23.squeeze(1)
            h3_enhanced = h3

            fused_mol = torch.cat([h1_enhanced, h2_enhanced, h3_enhanced], dim=1)
            mol_feat = self.mol_fusion_mlp(fused_mol)       # (B, mol_out_dim)
        else:
            mol_feat = torch.zeros(batch_size, 0, device=device)

        # ---------- 行为模态 ----------
        if not self.disable_behav:
            behav_feat = self.behav_encoder(behav_data)     # (B, behav_out_dim)
        else:
            behav_feat = torch.zeros(batch_size, 0, device=device)

        # ---------- 呼吸模态 ----------
        if not self.disable_breath:
            breath_feat = self.breath_encoder(breath_feat)  # (B, breath_out_dim)
        else:
            breath_feat = torch.zeros(batch_size, 0, device=device)

        # ---------- 第二级融合 ----------
        active_feats = []
        if not self.disable_mol:
            active_feats.append(mol_feat)
        if not self.disable_behav:
            active_feats.append(behav_feat)
        if not self.disable_breath:
            active_feats.append(breath_feat)

        n_active = len(active_feats)
        if n_active == 3:
            fused = self.mango_fusion(mol_feat, behav_feat, breath_feat)
        elif n_active == 2:
            cat_feat = torch.cat(active_feats, dim=1)
            fused = self.simple_fusion(cat_feat)
        else:  # n_active == 1
            fused = active_feats[0]

        out = self.regressor(fused)
        return out