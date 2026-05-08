"""
多模态深度学习主程序
依赖：
- config (已添加 mm_dl_params, model_type='multimodal_dl')
- data_loader, utils.data_preprocessor (原始预处理)
- data_preprocessor_mm (提供 load_molecular_data)
- multimodal_model (已定义模型结构)
- multimodal_trainer (提供 MultiModalTrainer)
- utils.results_calculator, utils.visualization_saver
"""

import os
import sys
import time
import numpy as np
import pandas as pd
import torch

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from config import config as con
from data_loader import DataLoader
from utils import data_preprocessor as Pre
from utils import results_calculator as Calculator
from utils import visualization_saver as Visualizer
from utils.data_preprocessor_mm import load_molecular_data  # 批量加载函数
from model.multimodal_trainer import MultiModalTrainer  # 训练器


def main():
    print("=" * 70)
    print("MULTIMODAL DEEP LEARNING ENCODING MODEL")
    print("=" * 70)
    start_time = time.time()

    try:
        # 1. 初始化配置（假设 config 已包含多模态参数）
        config = con.Config()
        config.update_paths()
        # 如果 config 中没有 model_type，手动设置
        if not hasattr(config, 'model_type'):
            config.model_type = 'multimodal_dl'

        # 2. 加载原始 fMRI 和行为数据
        print("\n[Step 1] Loading fMRI and behavior data...")
        data_loader = DataLoader(config)
        raw_data = data_loader.load_all_data()

        # 3. 预处理
        print("\n[Step 2] Preprocessing fMRI and behavior...")
        preprocessor = Pre.DataPreprocessor(config)
        behav_processed = preprocessor.preprocess_behavior(raw_data['behavior'])
        fmri_processed = preprocessor.preprocess_fmri(
            raw_data['fmri'], raw_data['argmaxes'], raw_data['mask']
        )
        # 转置为 (n_odors, n_voxels)
        fmri_responses = fmri_processed['selected_responses'].T
        # 检查全零的气味（行）
        zero_odors = np.where(np.all(fmri_responses == 0, axis=1))[0]
        print(f"全零的气味数量: {len(zero_odors)}")
        if len(zero_odors) > 0:
            print(f"全零的气味索引: {zero_odors}")

        # 检查全零的体素（列）
        zero_voxels = np.where(np.all(fmri_responses == 0, axis=0))[0]
        print(f"全零的体素数量: {len(zero_voxels)} / {fmri_responses.shape[1]}")
        if len(zero_voxels) > 0:
            print(f"全零体素占比: {len(zero_voxels) / fmri_responses.shape[1] * 100:.2f}%")

        nonzero_mask = np.any(fmri_responses != 0, axis=0)
        fmri_responses = fmri_responses[:, nonzero_mask]
        zero_odors = np.where(np.all(fmri_responses == 0, axis=1))[0]
        print(f"全零的气味数量: {len(zero_odors)}")
        if len(zero_odors) > 0:
            print(f"全零的气味索引: {zero_odors}")

        # 检查全零的体素（列）
        zero_voxels = np.where(np.all(fmri_responses == 0, axis=0))[0]
        print(f"全零的体素数量: {len(zero_voxels)} / {fmri_responses.shape[1]}")
        if len(zero_voxels) > 0:
            print(f"全零体素占比: {len(zero_voxels) / fmri_responses.shape[1] * 100:.2f}%")
        # 4. 获取 CID 列表（顺序必须与 behav_processed 一致）
        print("\n[Step 3] Loading molecular data...")

        # 方式1：从 statpath 下的 odor_cids.csv 读取（推荐）
        cid_file = os.path.join(config.statpath, "cid_level_breath_features.csv")
        if os.path.exists(cid_file):
            cid_df = pd.read_csv(cid_file)
            # 假设 CSV 的第一列是 CID，且行顺序与行为数据完全一致
            cids = cid_df.iloc[:, 0].astype(int).tolist()
            print(f"Loaded {len(cids)} CIDs from {cid_file}")

        # 分子数据目录（默认 pubchem_data，可根据实际情况修改）
        mol_data_dir = os.path.join(config.root_dir, "pubchem_data")
        graph_list, pos_list = load_molecular_data(cids, mol_data_dir, use_3d=True)
        print(f"Loaded {len(graph_list)} molecules")

        # 加载 SMILES 指纹
        smiles_csv = r"E:/Python/File/NEMO/utils/pubchem_data/canonical_smiles.csv"
        smiles_features = data_loader.load_smiles_features(cids, smiles_csv)

        # 加载呼吸特征
        breath_csv = os.path.join(config.statpath, "cid_level_breath_features.csv")
        breath_features = data_loader.load_breath_features(cids, breath_csv)

        # 5. 训练多模态模型（K 折交叉验证）
        print("\n[Step 4] Training multi-modal model...")
        trainer = MultiModalTrainer(
            config,
            graph_list,
            pos_list,
            behav_processed,  # (n_odors, n_behav_feat)
            fmri_responses,  # (n_odors, n_voxels)
            smiles_features,
            breath_features
        )
        model_results = trainer.train_loocv(ablation='breath')  # 返回兼容的字典
        # 消融：移除分子模态（仅行为+呼吸）
        # results_no_mol = trainer.train_loocv(ablation='mol')

        # 消融：移除行为模态（仅分子+呼吸）
        # results_no_behav = trainer.train_loocv(ablation='behav')

        # 消融：移除呼吸模态（仅分子+行为）
        # results_no_breath = trainer.train_loocv(ablation='breath')

        # 6. 后处理：统计显著性、平滑等（复用原有工具）
        print("\n[Step 5] Post-processing (significance, smoothing)...")
        calculator = Calculator.ResultsCalculator(config)
        n_odors = fmri_responses.shape[0]

        # 计算统计显著性（基于体素相关系数，不需要 3D 图）
        model_results = calculator.calculate_statistical_significance(model_results, n_odors)

        # 7. 保存结果
        print("\n[Step 6] Saving results...")
        saver = Visualizer.VisualizationSaver(config)
        saver.save_results(model_results, fmri_processed)

        # 8. 汇总输出
        elapsed = time.time() - start_time
        print("\n" + "=" * 70)
        print("PROCESSING COMPLETED SUCCESSFULLY!")
        print("=" * 70)
        print(f"Total time: {elapsed:.2f} seconds ({elapsed / 60:.2f} minutes)")
        print(f"Results saved in: {config.respath}")
        print("\nSUMMARY STATISTICS:")
        print(f"  Number of voxels: {fmri_responses.shape[1]}")
        print(f"  Number of odors: {n_odors}")
        print(f"  Number of behavior features: {behav_processed.shape[1]}")
        print(f"  Mean correlation: {np.nanmean(model_results['corr_voxel']):.4f}")
        print(f"  Max correlation: {np.nanmax(model_results['corr_voxel']):.4f}")
        if 'r_threshold' in model_results:
            print(f"  FDR threshold (r): {model_results['r_threshold']:.4f}")
            sig = np.sum(model_results['p_values'] < config.fdr_alpha)
            print(f"  Significant voxels (FDR<0.05): {sig}")

    except Exception as e:
        print(f"\nERROR: {str(e)}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
