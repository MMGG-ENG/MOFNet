"""
配置文件：定义所有模型参数
"""


class Config:
    """配置类，包含所有模型参数"""

    def __init__(self):
        # 基本参数
        self.subject_id = 1
        self.model_name = 'S2_EM_LOOCV_Python'
        self.root_dir = './Data'

        # 数据路径
        self.respath = f'./Data/EM_{self.subject_id:02d}/{self.model_name}'
        self.statpath = f'./Data/supporting_files/NEMO_s{self.subject_id:02d}'

        # 掩膜设置
        self.mask_anat_name = 'rwAmygdala'  # 'EEM' for whole brain, or 'rwOFC', 'rwAPC', 'rwPPC','rwAmygdala', etc.

        # 行为数据预处理
        self.behav_options = {
            'pca_anal': None,  # PCA variance threshold
            'intercept': False,  # Add intercept term
            'orthog': False,  # Orthogonalization
            'normalization': True,  # Normalize features
            'binarize': None,  # [threshold, start_index] or None
            'rem_low': False  # Remove low variance features
        }

        # fMRI数据预处理
        self.normalize_vox = True  # Normalize voxel responses

        # 分子图设置
        self.model_type = 'multimodal_dl'  # 'linear', 'simple_dl', 'multimodal_dl'
        self.mm_dl_params = {
            # 原子特征维度（不变）
            'atom_feat_dim': 10,

            # ----- 1D SMILES 编码器（轻量）-----
            'smiles_embed_dim': 64,
            'smiles_hidden_dim': 32,
            'smiles_num_layers': 2,
            'smiles_num_heads': 2,
            'smiles_out_dim': 16,  # 输出16维

            # ----- 2D GIN 编码器（轻量）-----
            'gin_hidden_dim': 32,
            'gin_out_dim': 16,
            'gin_num_layers': 2,

            # ----- 3D 点云编码器（极轻）-----
            'point_hidden_dim': 16,
            'point_out_dim': 8,

            # ----- 第一级融合参数 -----
            'fusion_unify_dim': 16,  # 交叉注意力统一维度
            'mol_fusion_hidden': 32,
            'mol_fusion_out': 16,  # 最终分子特征维度

            # ----- 行为编码器（高维）-----
            'behav_hidden_dim': 64,
            'behav_out_dim': 64,

            # ----- 呼吸编码器（高维）-----
            'breath_hidden_dim': 32,
            'breath_out_dim': 32,

            'mango_fused_dim': 128,
            'mango_num_layers': 3,
            'mango_num_heads': 4,

            # ----- 第二级融合回归头 -----mango_fused_dim
            'fusion_hidden_dims': [128, 64],  # 回归头隐藏层
            'dropout': 0.0,
            'learning_rate': 0.001,
            'batch_size': 8,
            'n_epochs': 100,
            'early_stop_patience': 10
        }


        self.kfold_splits = 5

        # 模型参数
        self.regul = 2  # 0: no reg, 1: lasso, 2: ridge, 1.5: elastic net
        self.lambda_val = 0  # Regularization strength
        self.cross_val_regul = True  # Cross-validate regularization
        self.krange = [0.001, 0.01, 0.05, 0.1, 0.5, 1.0, 5.0, 10.0]  # Lambda values for cross-validation

        # 结果处理
        self.smoothing_sigma = 1.0  # Gaussian smoothing sigma
        self.fdr_alpha = 0.05  # FDR significance level

        # 可视化
        self.save_figures = True
        self.fig_dpi = 600

    def update_paths(self):
        """更新路径"""
        self.respath = f'./Data/EM_{self.subject_id:02d}/{self.model_name}'
        self.statpath = f'./Data/supporting_files/NEMO_s{self.subject_id:02d}'