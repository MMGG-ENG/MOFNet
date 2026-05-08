"""
主程序：协调整个编码模型流程
"""

import os
import sys
import time
from datetime import datetime

import numpy as np

# 添加当前目录到路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from config import config as con
from data_loader import DataLoader
from utils import data_preprocessor as Pre
from model import model_trainer as Trainer
from utils import results_calculator as Calculator
from utils import visualization_saver as Visualizer


def main():
    """主函数"""
    print("=" * 70)
    print("NEMO ENCODING MODEL - Python Implementation")
    print("=" * 70)

    # 记录开始时间
    start_time = time.time()

    try:
        # 步骤0: 初始化配置
        print("\n[Step 0] Initializing configuration...")
        config = con.Config()
        config.update_paths()

        # 步骤1: 加载数据
        print("\n[Step 1] Loading data...")
        data_loader = DataLoader(config)
        raw_data = data_loader.load_all_data()
        # 在加载数据后，预处理前添加
        print(f"\n=== CHECKING DATA PASSING ===")
        print(f"1. Raw fMRI data type: {type(raw_data['fmri'])}")
        print(f"2. Raw fMRI data id: {id(raw_data['fmri'])}")
        print(f"3. Raw fMRI data stats:")
        print(f"   Min: {np.nanmin(raw_data['fmri']):.4f}")
        print(f"   Max: {np.nanmax(raw_data['fmri']):.4f}")
        print(f"   Mean: {np.nanmean(raw_data['fmri']):.4f}")
        print(f"   Std: {np.nanstd(raw_data['fmri']):.4f}")

        # 检查是否有NaN
        nan_count = np.sum(np.isnan(raw_data['fmri']))
        total_count = raw_data['fmri'].size
        print(f"   NaN count: {nan_count}/{total_count} ({100 * nan_count / total_count:.2f}%)")

        # 检查argmaxes
        if raw_data['argmaxes'] is not None:
            print(f"\n4. Argmaxes stats:")
            print(f"   Shape: {raw_data['argmaxes'].shape}")
            print(f"   Values: {np.unique(raw_data['argmaxes'])}")
        # 步骤2: 预处理数据
        print("\n[Step 2] Preprocessing data...")
        preprocessor = Pre.DataPreprocessor(config)

        # 预处理行为数据
        behav_processed = preprocessor.preprocess_behavior(raw_data['behavior'])

        # 预处理fMRI数据
        fmri_processed = preprocessor.preprocess_fmri(
            raw_data['fmri'],
            raw_data['argmaxes'],
            raw_data['mask']
        )
        # 在预处理后添加以下代码
        print(f"\n=== RAW DATA CHECK ===")
        print(f"1. Raw fMRI data shape: {raw_data['fmri'].shape}")
        print(f"   Min: {np.min(raw_data['fmri']):.4f}, Max: {np.max(raw_data['fmri']):.4f}")
        print(f"   Mean: {np.mean(raw_data['fmri']):.4f}, Std: {np.std(raw_data['fmri']):.4f}")

        print(f"\n2. Raw behavior data shape: {raw_data['behavior'].shape}")
        print(f"   Min: {np.min(raw_data['behavior']):.4f}, Max: {np.max(raw_data['behavior']):.4f}")
        print(f"   Mean: {np.mean(raw_data['behavior']):.4f}, Std: {np.std(raw_data['behavior']):.4f}")

        print(f"\n3. Argmaxes: {raw_data['argmaxes'][:10] if raw_data['argmaxes'] is not None else 'None'}")

        print(f"\n=== PREPROCESSED DATA CHECK ===")
        print(f"1. Processed behavior data shape: {behav_processed.shape}")
        print(f"   First 5 rows, all columns:")
        print(behav_processed[:5, :])

        print(f"\n2. Selected fMRI responses shape: {fmri_processed['selected_responses'].shape}")
        print(f"   Stats - Min: {np.min(fmri_processed['selected_responses']):.4f}, "
              f"Max: {np.max(fmri_processed['selected_responses']):.4f}")
        print(f"   Mean: {np.mean(fmri_processed['selected_responses']):.4f}, "
              f"Std: {np.std(fmri_processed['selected_responses']):.4f}")
        # 步骤3: 训练模型
        print("\n[Step 3] Training encoding model...")
        trainer = Trainer.ModelTrainer(config)
        model_results = trainer.train_encoding_model(fmri_processed, behav_processed)

        # 步骤4: 计算结果
        print("\n[Step 4] Calculating results...")
        calculator = Calculator.ResultsCalculator(config)

        # 计算相关系数
        model_results = calculator.calculate_correlations(model_results, fmri_processed)

        # 创建3D图
        model_results = calculator.create_correlation_map(model_results, fmri_processed)

        # 平滑
        model_results = calculator.smooth_correlation_map(model_results)

        # 统计显著性
        n_odors = behav_processed.shape[0]
        model_results = calculator.calculate_statistical_significance(model_results, n_odors)

        # 步骤5: 保存结果
        print("\n[Step 5] Saving results...")
        saver = Visualizer.VisualizationSaver(config)
        saver.save_results(model_results, fmri_processed)

        # 计算运行时间
        end_time = time.time()
        total_time = end_time - start_time

        print("\n" + "=" * 70)
        print("PROCESSING COMPLETED SUCCESSFULLY!")
        print("=" * 70)
        print(f"Total time: {total_time:.2f} seconds ({total_time / 60:.2f} minutes)")
        print(f"Results saved in: {config.respath}")
        print(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print("=" * 70)

        # 打印汇总统计
        print("\nSUMMARY STATISTICS:")
        print("-" * 40)
        print(f"Number of voxels: {len(fmri_processed['voxel_indices'])}")
        print(f"Number of odors: {n_odors}")
        print(f"Number of features: {behav_processed.shape[1]}")
        print(f"Mean correlation: {np.nanmean(model_results['corr_voxel']):.4f}")
        print(f"Max correlation: {np.nanmax(model_results['corr_voxel']):.4f}")
        print(f"FDR threshold (r): {model_results['r_threshold']:.4f}")
        print(f"Significant voxels (FDR<0.05): {np.sum(model_results['p_values'] < 0.05)}")

    except Exception as e:
        print(f"\nERROR: {str(e)}")
        print("\nTraceback:")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()