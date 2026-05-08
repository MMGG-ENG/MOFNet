"""
可视化与保存模块
"""

import numpy as np
import nibabel as nib
import matplotlib.pyplot as plt
from matplotlib import cm
from scipy.io import savemat
import os


class VisualizationSaver:
    """可视化与保存类"""

    def __init__(self, config):
        self.config = config

    def save_results(self, results, fmri_data):
        """保存所有结果"""
        print("\n" + "=" * 60)
        print("Step 9: Saving Results")
        print("=" * 60)

        # 1. 保存NIfTI文件
        self._save_nifti_files(results, fmri_data)

        # 2. 保存MATLAB格式文件
        # self._save_matlab_files(results, fmri_data)

        # 3. 保存NumPy数组
        self._save_numpy_files(results)

        # 4. 保存可视化图像
        if self.config.save_figures:
            self._save_visualizations(results, fmri_data)

        print(f"All results saved to: {self.config.respath}")

    def _save_nifti_files(self, results, fmri_data):
        """保存NIfTI文件"""
        # 从results中获取mask信息
        if 'mask_info' in results:
            mask_affine = results['mask_info']['affine']
        elif 'mask_affine' in fmri_data:
            mask_affine = fmri_data['mask_affine']
        else:
            # 使用默认仿射矩阵
            mask_affine = np.eye(4)
            print("Warning: Using default affine matrix")

        # 原始相关系数图
        if 'corr_map_3d' in results:
            corr_img = nib.Nifti1Image(results['corr_map_3d'], mask_affine)
            corr_path = os.path.join(self.config.respath, 'corr_voxel_3d.nii')
            nib.save(corr_img, corr_path)
            print(f"  Saved: corr_voxel_3d.nii")

        # 平滑相关系数图
        if 'smoothed_corr_map' in results:
            smoothed_img = nib.Nifti1Image(results['smoothed_corr_map'], mask_affine)
            smoothed_path = os.path.join(self.config.respath, 'smoothed_corr_voxel_3d.nii')
            nib.save(smoothed_img, smoothed_path)
            print(f"  Saved: smoothed_corr_voxel_3d.nii")

        # Z值图
        if 'corr_z' in results:
            z_img = nib.Nifti1Image(results['corr_z'], mask_affine)
            z_path = os.path.join(self.config.respath, 'corr_z_map.nii')
            nib.save(z_img, z_path)
            print(f"  Saved: corr_z_map.nii")

    def _save_matlab_files(self, results, fmri_data):
        """保存MATLAB格式文件"""
        # 准备数据字典
        matlab_dict = {
            'corr_voxel': results['corr_voxel'],
            'corr_map_3d': results['corr_map_3d'],
            'smoothed_corr_map': results['smoothed_corr_map'],
            'train_cell': results['train_cell'],
            'test_cell': results['test_cell'],
            'pred_cell': results['pred_cell'],
            'lambda_mat': results['lambda_mat'],
            'r_threshold': results['r_threshold'],
            'p_values': results['p_values'],
            'voxel_indices': fmri_data['voxel_indices']
        }

        if 'corr_z' in results:
            matlab_dict['corr_z'] = results['corr_z']

        # 保存MATLAB文件
        matlab_path = os.path.join(self.config.respath, f'{self.config.mask_anat_name}.mat')
        savemat(matlab_path, matlab_dict)
        print(f"  Saved: {self.config.mask_anat_name}.mat")

    def _save_numpy_files(self, results):
        """保存NumPy数组"""
        np.save(os.path.join(self.config.respath, 'corr_voxel.npy'), results['corr_voxel'])
        np.save(os.path.join(self.config.respath, 'train_cell.npy'), results['train_cell'])
        np.save(os.path.join(self.config.respath, 'test_cell.npy'), results['test_cell'])
        np.save(os.path.join(self.config.respath, 'pred_cell.npy'), results['pred_cell'])

        print(f"  Saved: corr_voxel.npy, train_cell.npy, test_cell.npy, pred_cell.npy")

    def _save_visualizations(self, results, fmri_data):
        """保存可视化图像"""
        print("\n" + "=" * 60)
        print("Step 10: Creating Visualizations")
        print("=" * 60)

        # # 创建图形
        # fig = self._create_correlation_plots(results, fmri_data)
        #
        # # 保存图形
        # fig_path = os.path.join(self.config.respath, 'correlation_maps.png')
        # fig.savefig(fig_path, dpi=self.config.fig_dpi, bbox_inches='tight')
        # print(f"  Saved: correlation_maps.png")

        # 创建直方图
        fig_hist = self._create_histogram(results)
        hist_path = os.path.join(self.config.respath, 'correlation_histogram.png')
        fig_hist.savefig(hist_path, dpi=self.config.fig_dpi, bbox_inches='tight')
        print(f"  Saved: correlation_histogram.png")

        plt.close('all')

    def _create_correlation_plots(self, results, fmri_data):
        """创建相关系数图"""
        corr_map = results['smoothed_corr_map']

        # 找到相关性最高的切片
        max_slice_z = np.nanargmax(np.nanmax(corr_map, axis=(0, 1)))
        max_slice_y = np.nanargmax(np.nanmax(corr_map, axis=(0, 2)))
        max_slice_x = np.nanargmax(np.nanmax(corr_map, axis=(1, 2)))

        slices = [max_slice_x, max_slice_y, max_slice_z]
        titles = ['Coronal (X)', 'Sagittal (Y)', 'Axial (Z)']

        # 创建图形
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        axes = axes.flatten()

        # 绘制原始和平滑后的切片
        for i, (slice_idx, title) in enumerate(zip(slices, titles)):
            # 原始图
            if i == 0:
                slice_data = corr_map[slice_idx, :, :]
            elif i == 1:
                slice_data = corr_map[:, slice_idx, :]
            else:
                slice_data = corr_map[:, :, slice_idx]

            # 应用阈值
            slice_data_thresh = slice_data.copy()
            threshold = results['r_threshold']
            slice_data_thresh[np.abs(slice_data_thresh) < threshold] = 0

            # 绘制
            ax = axes[i]
            im = ax.imshow(slice_data_thresh, cmap='RdBu_r',
                           vmin=-0.5, vmax=0.5, aspect='auto')
            ax.set_title(f'{title} - Slice {slice_idx}')
            ax.axis('off')

        # 添加色标
        plt.colorbar(im, ax=axes[:3], orientation='horizontal',
                     fraction=0.02, pad=0.04, label='Correlation')

        # 添加标题
        plt.suptitle(f'Encoding Model Correlations (Subject {self.config.subject_id}, '
                     f'ROI: {self.config.mask_anat_name})', fontsize=14)

        plt.tight_layout()

        return fig

    def _create_histogram(self, results):
        """创建相关性直方图"""
        corr_voxel = results['corr_voxel']

        fig, axes = plt.subplots(1, 2, figsize=(12, 5))

        # 直方图
        axes[0].hist(corr_voxel, bins=50, edgecolor='black', alpha=0.7)
        axes[0].axvline(x=results['r_threshold'], color='red', linestyle='--',
                        label=f'FDR threshold (r={results["r_threshold"]:.3f})')
        axes[0].axvline(x=0, color='black', linestyle='-', alpha=0.5)
        axes[0].set_xlabel('Correlation Coefficient (r)')
        axes[0].set_ylabel('Number of Voxels')
        axes[0].set_title('Distribution of Correlation Coefficients')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)

        # 累积分布图
        sorted_corr = np.sort(corr_voxel)
        y_vals = np.arange(1, len(sorted_corr) + 1) / len(sorted_corr)

        axes[1].plot(sorted_corr, y_vals, linewidth=2)
        axes[1].axvline(x=results['r_threshold'], color='red', linestyle='--',
                        label=f'FDR threshold (r={results["r_threshold"]:.3f})')
        axes[1].set_xlabel('Correlation Coefficient (r)')
        axes[1].set_ylabel('Cumulative Proportion')
        axes[1].set_title('Cumulative Distribution Function')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)

        plt.suptitle(f'Correlation Statistics (Subject {self.config.subject_id})', fontsize=14)
        plt.tight_layout()

        return fig