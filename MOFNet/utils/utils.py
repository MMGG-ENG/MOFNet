"""
工具函数模块
"""

import numpy as np
from scipy import stats


def analyse_behav(behav_ratings, options=None):
    """
    分析行为评分（兼容MATLAB函数）

    参数:
    -----------
    behav_ratings : numpy数组
        行为评分矩阵
    options : dict
        预处理选项

    返回:
    --------
    processed_ratings : numpy数组
        处理后的行为评分
    """
    if options is None:
        return behav_ratings

    X = behav_ratings.copy()

    print("Analysing behavior data with options:")
    for key, value in options.items():
        print(f"  {key}: {value}")

    # 移除低方差特征
    if options.get('rem_low', False):
        var_threshold = np.percentile(np.var(X, axis=0), 25)
        high_var_idx = np.var(X, axis=0) > var_threshold
        X = X[:, high_var_idx]
        print(f"  Removed low variance features: {high_var_idx.sum()} kept")

    # 二值化
    if options.get('binarize'):
        threshold, start_idx = options['binarize']
        X[:, start_idx:] = (X[:, start_idx:] > threshold).astype(float)
        print(f"  Binarized features from index {start_idx}")

    # PCA
    if options.get('pca_anal'):
        from sklearn.decomposition import PCA
        pca_threshold = options['pca_anal']

        if pca_threshold < 1:
            pca = PCA(n_components=pca_threshold)
            X = pca.fit_transform(X)
            print(f"  PCA: {X.shape[1]} components "
                  f"(explained variance: {np.sum(pca.explained_variance_ratio_):.3f})")
        else:
            pca = PCA(n_components=int(pca_threshold))
            X = pca.fit_transform(X)
            print(f"  PCA: {X.shape[1]} components")

    # 正交化
    if options.get('orthog', False):
        from scipy.linalg import orth
        X = orth(X)
        print(f"  Orthogonalized: {X.shape}")

    # 标准化
    if options.get('normalization', False):
        from sklearn.preprocessing import StandardScaler
        scaler = StandardScaler()
        X = scaler.fit_transform(X)
        print(f"  Normalized: {X.shape}")

    # 添加截距项
    if options.get('intercept', True):
        X = np.hstack([np.ones((X.shape[0], 1)), X])
        print(f"  Added intercept: {X.shape}")

    return X


def r2p(r, n):
    """
    将相关系数转换为p值

    参数:
    -----------
    r : float or array
        相关系数
    n : int
        样本数量

    返回:
    --------
    p_value : float or array
        p值
    """
    if np.abs(r) >= 1:
        return 0

    # 计算t统计量
    t = r * np.sqrt((n - 2) / (1 - r ** 2))

    # 计算双尾p值
    p = 2 * (1 - stats.t.cdf(np.abs(t), n - 2))

    return p


def p2r(p, n):
    """
    将p值转换为相关系数

    参数:
    -----------
    p : float or array
        p值
    n : int
        样本数量

    返回:
    --------
    r : float or array
        相关系数
    """
    # 计算t统计量
    t = stats.t.ppf(1 - p / 2, n - 2)

    # 计算相关系数
    r = t / np.sqrt(n - 2 + t ** 2)

    return r


def fdr_benjhoc(p_values, alpha=0.05):
    """
    Benjamini-Hochberg FDR校正

    参数:
    -----------
    p_values : array
        p值数组
    alpha : float
        FDR水平

    返回:
    --------
    p_thresh : float
        校正后的p值阈值
    """
    # 排序p值
    p_sorted = np.sort(p_values)
    n = len(p_sorted)

    # 计算q值
    ranks = np.arange(1, n + 1)
    qvals = (p_sorted * n) / ranks

    # 找到显著阈值
    sig_idx = np.where(qvals <= alpha)[0]

    if len(sig_idx) > 0:
        p_thresh = p_sorted[sig_idx[-1]]
    else:
        p_thresh = 0

    return p_thresh


def nii_reshaper(data_flat, voxel_id, target_shape):
    """
    将展平的数据重塑为3D NIfTI形状

    参数:
    -----------
    data_flat : array
        展平的数据
    voxel_id : array
        体素索引
    target_shape : tuple
        目标形状

    返回:
    --------
    data_3d : array
        3D数据
    """
    data_3d = np.zeros(target_shape)

    for i, idx in enumerate(voxel_id):
        coords = np.unravel_index(idx, target_shape)
        data_3d[coords] = data_flat[i]

    return data_3d


def nansmooth3(data_3d, sigma=1.0):
    """
    3D数据平滑（处理NaN值）

    参数:
    -----------
    data_3d : array
        3D数据
    sigma : float
        高斯核标准差

    返回:
    --------
    smoothed_data : array
        平滑后的数据
    """
    from scipy.ndimage import gaussian_filter

    # 创建掩膜
    mask = ~np.isnan(data_3d)

    # 用0替换NaN
    data_filled = np.where(mask, data_3d, 0)

    # 平滑
    smoothed = gaussian_filter(data_filled, sigma=sigma)

    # 平滑掩膜
    mask_smoothed = gaussian_filter(mask.astype(float), sigma=sigma)

    # 避免除以0
    mask_smoothed[mask_smoothed == 0] = 1

    # 归一化
    smoothed_normalized = smoothed / mask_smoothed

    # 恢复NaN
    smoothed_normalized[~mask] = np.nan

    return smoothed_normalized


def write_reshaped_nifty(data_3d, statpath, is_smoothed=False, template_nii='ARC3_anatgw.nii'):
    """
    将3D数据写入NIfTI文件

    参数:
    -----------
    data_3d : array
        3D数据
    statpath : str
        保存路径
    is_smoothed : bool
        是否为平滑数据
    template_nii : str
        模板NIfTI文件
    """
    import nibabel as nib
    import os

    # 加载模板获取仿射矩阵
    template_path = os.path.join(statpath, template_nii)

    if os.path.exists(template_path):
        template_img = nib.load(template_path)
        affine = template_img.affine
    else:
        affine = np.eye(4)
        print(f"Warning: Template {template_path} not found. Using identity affine.")

    # 创建NIfTI图像
    if is_smoothed:
        filename = 'scorr_voxel_3d.nii'
    else:
        filename = 'corr_voxel_3d.nii'

    output_path = os.path.join(statpath, filename)
    img = nib.Nifti1Image(data_3d, affine)
    nib.save(img, output_path)

    print(f"Saved: {filename}")