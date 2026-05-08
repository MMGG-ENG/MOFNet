"""
结果计算模块
"""

import numpy as np
from scipy import stats
from scipy.ndimage import gaussian_filter


class ResultsCalculator:
    """结果计算类"""

    def __init__(self, config):
        self.config = config

    def calculate_correlations(self, results, fmri_data):
        """计算预测值与实际值的相关系数"""
        print("\n" + "=" * 60)
        print("Step 5: Calculating Correlations")
        print("=" * 60)

        n_voxels = results['pred_cell'].shape[0]
        corr_voxel = np.zeros(n_voxels)

        for voxel_idx in range(n_voxels):
            pred = results['pred_cell'][voxel_idx, :]
            test = results['test_cell'][voxel_idx, :]

            # 只计算有变化的体素
            if np.std(pred) > 0 and np.std(test) > 0:
                corr_matrix = np.corrcoef(pred, test)
                corr_voxel[voxel_idx] = corr_matrix[0, 1]
            else:
                corr_voxel[voxel_idx] = 0

        # 保存结果
        results['corr_voxel'] = corr_voxel

        print(f"Average correlation: {np.nanmean(corr_voxel):.4f}")
        print(f"Max correlation: {np.nanmax(corr_voxel):.4f}")
        print(f"Voxels with correlation > 0.3: {np.sum(corr_voxel > 0.3)}")

        return results

    def create_correlation_map(self, results, fmri_data):
        """创建3D相关系数图"""
        print("\n" + "=" * 60)
        print("Step 6: Creating 3D Correlation Map")
        print("=" * 60)

        # 方法1: 直接从fmri_data获取（推荐）
        if 'mask_shape' in fmri_data:
            mask_shape = fmri_data['mask_shape']
            print(f"Using mask shape from fmri_data: {mask_shape}")
        else:
            # 方法2: 从mask_data推断
            if 'mask_data' in fmri_data:
                mask_shape = fmri_data['mask_data'].shape
                print(f"Using mask shape from mask_data: {mask_shape}")
            else:
                # 方法3: 作为最后的手段，使用硬编码（不推荐）
                mask_shape = (104, 96, 42)
                print(f"Warning: Using hardcoded mask shape: {mask_shape}")

        # 验证mask形状
        print(f"Mask shape: {mask_shape}")
        print(f"Mask size: {np.prod(mask_shape)} voxels")

        # 获取仿射矩阵
        mask_affine = fmri_data.get('mask_affine', np.eye(4))

        voxel_indices = fmri_data['voxel_indices']
        corr_voxel = results['corr_voxel']

        corr_map_3d = np.zeros(mask_shape)

        # 将相关系数映射回3D空间
        for i, voxel_idx in enumerate(voxel_indices):
            coords_3d = np.unravel_index(voxel_idx, mask_shape)
            corr_map_3d[coords_3d] = corr_voxel[i]

        # 将非掩膜区域设为NaN
        if 'mask_flat' in fmri_data:
            # 将mask_flat重塑为3D
            mask_3d = fmri_data['mask_flat'].reshape(mask_shape)
            corr_map_3d[~mask_3d] = np.nan
        elif 'mask_data' in fmri_data:
            # 使用原始mask数据
            mask_3d = fmri_data['mask_data'] > 0
            corr_map_3d[~mask_3d] = np.nan
        else:
            print("Warning: No mask data found for setting NaN values")

        results['corr_map_3d'] = corr_map_3d
        results['mask_info'] = {
            'shape': mask_shape,
            'affine': mask_affine
        }

        print(f"3D correlation map created: shape {corr_map_3d.shape}")

        return results

    def smooth_correlation_map(self, results):
        """平滑相关系数图"""
        print("\n" + "=" * 60)
        print("Step 7: Smoothing Correlation Map")
        print("=" * 60)

        # 应用Fisher z变换
        corr_z = np.arctanh(results['corr_map_3d'])
        corr_z[~np.isfinite(corr_z)] = 0

        # 高斯平滑
        smoothed_z = gaussian_filter(corr_z, sigma=self.config.smoothing_sigma)

        # 变换回相关系数
        smoothed_corr = np.tanh(smoothed_z)

        results['smoothed_corr_map'] = smoothed_corr
        results['corr_z'] = corr_z

        print(f"Smoothed correlation map (sigma={self.config.smoothing_sigma})")

        return results

    def calculate_statistical_significance(self, results, n_odors):
        """计算统计显著性"""
        print("\n" + "=" * 60)
        print("Step 8: Statistical Significance Testing")
        print("=" * 60)

        corr_voxel = results['corr_voxel']
        p_values = np.zeros_like(corr_voxel)

        # 计算p值
        for i, r in enumerate(corr_voxel):
            if np.isfinite(r) and abs(r) < 1:
                # t统计量
                t_stat = r * np.sqrt((n_odors - 2) / (1 - r ** 2))
                # 双尾p值
                p_values[i] = 2 * (1 - stats.t.cdf(abs(t_stat), n_odors - 2))
            else:
                p_values[i] = 1

        # FDR校正
        r_threshold = self._apply_fdr_correction(p_values, n_odors)

        results['p_values'] = p_values
        results['r_threshold'] = r_threshold

        print(f"FDR-corrected r-threshold (p<{self.config.fdr_alpha}): {r_threshold:.4f}")

        return results

    def _apply_fdr_correction(self, p_values, n_odors):
        """应用FDR校正"""
        # 排序p值
        pvals_sorted = np.sort(p_values)
        n_tests = len(pvals_sorted)

        # 计算q值
        ranks = np.arange(1, n_tests + 1)
        qvals = (pvals_sorted * n_tests) / ranks

        # 找到FDR阈值
        fdr_threshold_idx = np.where(qvals <= self.config.fdr_alpha)[0]

        if len(fdr_threshold_idx) > 0:
            p_threshold = pvals_sorted[fdr_threshold_idx[-1]]
            # 将p阈值转换为r阈值
            t_threshold = stats.t.ppf(1 - p_threshold / 2, n_odors - 2)
            r_threshold = t_threshold / np.sqrt(n_odors - 2 + t_threshold ** 2)
        else:
            r_threshold = 0

        return r_threshold