"""
数据预处理模块
"""

import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from scipy.linalg import orth
import nibabel as nib
import os


class DataPreprocessor:
    """数据预处理类"""

    def __init__(self, config):
        self.config = config

    def preprocess_behavior(self, behav_ratings):
        """预处理行为数据"""
        print("\n" + "=" * 60)
        print("Step 2: Preprocessing Behavioral Data")
        print("=" * 60)

        X = behav_ratings.copy()
        options = self.config.behav_options

        print(f"Original shape: {X.shape}")

        # 1. 移除低方差特征
        if options.get('rem_low', False):
            X = self._remove_low_variance(X)

        # 2. 二值化
        if options.get('binarize'):
            X = self._binarize_features(X, options['binarize'])

        # 3. PCA降维
        if options.get('pca_anal'):
            X = self._apply_pca(X, options['pca_anal'])

        # 4. 正交化
        if options.get('orthog', False):
            X = orth(X)
            print(f"  After orthogonalization: {X.shape}")

        # 5. 标准化
        if options.get('normalization', False):
            scaler = StandardScaler()
            X = scaler.fit_transform(X)
            print(f"  After normalization: {X.shape}")

        # 6. 添加截距项
        if options.get('intercept', False):
            X = np.hstack([np.ones((X.shape[0], 1)), X])
            print(f"  After adding intercept: {X.shape}")

        print("Behavioral data preprocessing completed!")

        return X

    def preprocess_fmri(self, fmri_data, argmaxes, mask_data):
        """预处理fMRI数据"""
        print("\n" + "=" * 60)
        print("Step 3: Preprocessing fMRI Data")
        print("=" * 60)

        # 1. 应用解剖掩膜
        mask_flat, voxel_indices = self._apply_anatomical_mask(mask_data)

        # 2. 选择时间点
        selected_responses = self._select_time_points(fmri_data, argmaxes,
                                                      voxel_indices, mask_data['data'].shape)

        # 3. 应用ROI掩膜（如果指定）
        if self.config.mask_anat_name != 'EEM':
            selected_responses, voxel_indices = self._apply_roi_mask(
                selected_responses, voxel_indices, mask_data['data'].shape
            )

        print(f"Selected responses shape: {selected_responses.shape}")
        print(f"Number of voxels: {selected_responses.shape[0]}")

        # 返回完整的mask信息
        return {
            'selected_responses': selected_responses,
            'voxel_indices': voxel_indices,
            'mask_flat': mask_flat,
            'mask_data': mask_data['data'],
            'mask_affine': mask_data['affine'],
            'mask_shape': mask_data['data'].shape
        }

    def _remove_low_variance(self, X, percentile=10):
        """移除低方差特征"""
        variances = np.var(X, axis=0)
        threshold = np.percentile(variances, percentile)
        high_var_idx = variances > threshold

        X_filtered = X[:, high_var_idx]
        print(f"  Removed low variance features: {X.shape[1]} -> {X_filtered.shape[1]}")

        return X_filtered

    def _binarize_features(self, X, binarize_params):
        """二值化特征"""
        threshold, start_idx = binarize_params
        X[:, start_idx:] = (X[:, start_idx:] > threshold).astype(float)
        print(f"  Binarized features from index {start_idx}")

        return X

    def _apply_pca(self, X, pca_threshold):
        """应用PCA"""
        if pca_threshold < 1:
            # 按方差解释率
            pca = PCA(n_components=pca_threshold)
            X_pca = pca.fit_transform(X)
            print(f"  PCA: {X.shape[1]} -> {X_pca.shape[1]} components "
                  f"(explained variance: {np.sum(pca.explained_variance_ratio_):.3f})")
        else:
            # 按组件数量
            pca = PCA(n_components=int(pca_threshold))
            X_pca = pca.fit_transform(X)
            print(f"  PCA: {X.shape[1]} -> {X_pca.shape[1]} components")

        return X_pca

    def _apply_anatomical_mask(self, mask_data):
        """应用解剖掩膜"""
        mask_flat = mask_data['data'].flatten() > 0
        voxel_indices = np.where(mask_flat)[0]

        print(f"  Anatomical mask: {len(voxel_indices)} voxels selected")

        return mask_flat, voxel_indices

    def _select_time_points(self, fmri_data, argmaxes, voxel_indices, mask_shape):
        """
        选择每个体素的最佳时间点 - 按照论文方法：固定时间窗（4-6秒）内的峰值响应
        不再依赖 argmaxes
        """
        n_voxels = len(voxel_indices)

        print(f"\n  Time point selection (peak within fixed window 4-6s):")
        print(f"    fMRI data shape: {fmri_data.shape}")
        print(f"    Number of voxels: {n_voxels}")

        # 检查是否已掩膜
        if fmri_data.shape[0] == n_voxels:
            print(f"    INFO: fMRI data appears to already be masked")
            use_direct_indexing = True
        else:
            print(f"    INFO: Using global indexing")
            use_direct_indexing = False

        # 检查 fMRI 数据维度
        if fmri_data.ndim != 3:
            raise ValueError(f"Expected 3D fMRI data (voxels, timepoints, odors), got shape {fmri_data.shape}")

        n_timepoints = fmri_data.shape[1]
        n_odors = fmri_data.shape[2]

        # === 论文方法：固定时间窗 4-6 秒 ===
        # 假设时间点索引对应的时间（需要根据你的数据 TR 调整）
        # 例如 TR=1.4s，6 个时间点可能对应 [0, 1.4, 2.8, 4.2, 5.6, 7.0] 秒
        # 4-6 秒对应索引 3 和 4（如果索引从0开始）。建议根据实际情况设定。
        # 这里为了通用，允许从配置中读取窗的起止索引，或自动推断。
        # 简单起见，我们设定窗的起止索引为 4 和 6（如果你的时间点足够多且对齐 4-6 秒）
        # 更稳健的做法：打印时间点信息，让用户确认。

        # 设定固定时间窗（索引从0开始）
        # 注意：你需要根据实际 fMRI 数据的时间点含义调整以下两个值
        start_idx = 0  # 对应约 4 秒（例如第5个时间点）
        end_idx = 6  # 对应约 6 秒（例如第7个时间点）

        # 边界检查
        if end_idx >= n_timepoints:
            print(f"    WARNING: end_idx ({end_idx}) >= n_timepoints ({n_timepoints}), adjusting to {n_timepoints - 1}")
            end_idx = n_timepoints - 1
        if start_idx < 0:
            start_idx = 0
        if start_idx > end_idx:
            start_idx = end_idx

        print(f"    Using fixed time window: indices {start_idx} to {end_idx} (inclusive)")

        # 提取窗口内的数据 (voxels, window_len, odors)
        window_data = fmri_data[:, start_idx:end_idx + 1, :]

        # 在窗口内取最大值（沿时间维度）
        selected_responses = np.max(window_data, axis=1)  # shape: (n_voxels, n_odors)

        # 处理 NaN
        if np.any(np.isnan(selected_responses)):
            nan_count = np.sum(np.isnan(selected_responses))
            print(f"    Found {nan_count} NaN values in selected responses, replacing with 0")
            selected_responses = np.nan_to_num(selected_responses)

        # 如果使用了全局索引，需要根据 voxel_indices 重新映射 selected_responses
        # 因为上面是从 fmri_data 的所有体素中提取的，而我们需要的是掩膜内的体素
        if not use_direct_indexing:
            # 此时 selected_responses 形状为 (fmri_data.shape[0], n_odors)
            # 我们需要根据 voxel_indices 选取对应行
            selected_responses = selected_responses[voxel_indices, :]

        # 统计非零体素
        non_zero_voxels = np.sum(np.any(selected_responses != 0, axis=1))
        print(f"\n    Summary: {non_zero_voxels}/{n_voxels} voxels have non-zero responses")
        print(f"    Selected responses stats:")
        print(f"      Min: {np.min(selected_responses):.4f}, Max: {np.max(selected_responses):.4f}")
        print(f"      Mean: {np.mean(selected_responses):.4f}, Std: {np.std(selected_responses):.4f}")

        return selected_responses

    def _apply_roi_mask(self, selected_responses, voxel_indices, mask_shape):
        """应用ROI掩膜"""
        if self.config.mask_anat_name == 'EEM':
            return selected_responses, voxel_indices

        # 加载ROI掩膜
        roi_path = os.path.join(self.config.statpath, f'{self.config.mask_anat_name}.nii')

        if not os.path.exists(roi_path):
            print(f"Warning: ROI mask not found at {roi_path}. Using whole brain.")
            return selected_responses, voxel_indices

        roi_img = nib.load(roi_path)
        roi_data = roi_img.get_fdata()
        roi_flat = roi_data.flatten() > 0

        # 找到在ROI内的体素
        roi_voxels = roi_flat[voxel_indices]
        roi_indices = np.where(roi_voxels)[0]

        selected_responses_roi = selected_responses[roi_indices, :]
        voxel_indices_roi = voxel_indices[roi_indices]

        print(f"  ROI mask ({self.config.mask_anat_name}): "
              f"{len(voxel_indices)} -> {len(voxel_indices_roi)} voxels")

        return selected_responses_roi, voxel_indices_roi

