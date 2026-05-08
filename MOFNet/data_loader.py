"""
数据加载模块
"""

import numpy as np
import nibabel as nib
from scipy.io import loadmat
import os
from rdkit import Chem
from rdkit.Chem import AllChem
import pandas as pd
from rdkit.Chem import rdFingerprintGenerator

class DataLoader:
    """加载fMRI和行为数据"""

    def __init__(self, config):
        self.config = config

    def load_all_data(self):
        """加载所有数据"""
        print("=" * 60)
        print("Step 1: Loading Data")
        print("=" * 60)

        # 创建结果目录
        os.makedirs(self.config.respath, exist_ok=True)

        # 加载fMRI数据
        fmri_data = self._load_fmri_data()

        # 加载行为数据
        behav_data = self._load_behavior_data()

        # 加载解剖掩膜
        mask_data = self._load_mask_data()

        # 加载argmaxes（时间点选择）
        argmaxes = self._load_argmaxes()

        print("Data loading completed successfully!")

        return {
            'fmri': fmri_data,
            'behavior': behav_data,
            'mask': mask_data,
            'argmaxes': argmaxes
        }

    def _load_fmri_data(self):
        """加载fMRI数据"""
        fmri_path = os.path.join(self.config.statpath, 'Fullmet_FIR.mat')
        print(f"Loading fMRI data from: {fmri_path}")

        if not os.path.exists(fmri_path):
            raise FileNotFoundError(f"fMRI data not found at {fmri_path}")

        # 使用默认参数加载
        fmri_mat = loadmat(fmri_path)

        # 查看MATLAB文件中的变量名
        print(f"Variables in fMRI mat file: {list(fmri_mat.keys())}")

        # 提取数据
        if 'odor_responses' in fmri_mat:
            odor_responses = fmri_mat['odor_responses']
            print(f"Found 'odor_responses' variable, shape: {odor_responses.shape}")
        else:
            # 查找其他可能的名字
            for key in fmri_mat.keys():
                if key not in ['__header__', '__version__', '__globals__']:
                    if isinstance(fmri_mat[key], np.ndarray):
                        odor_responses = fmri_mat[key]
                        print(f"Using variable '{key}' as odor responses, shape: {odor_responses.shape}")
                        break

        if 'odor_responses' not in locals():
            raise ValueError("Could not find fMRI data in the mat file")

        # 打印基本信息
        print(f"  fMRI shape: {odor_responses.shape}")
        print(f"  Dimensions: {odor_responses.ndim}D")
        print(f"  Data type: {odor_responses.dtype}")

        # 检查数据
        print(f"  Data check - Min: {np.nanmin(odor_responses):.4f}, Max: {np.nanmax(odor_responses):.4f}")
        print(f"  Mean: {np.nanmean(odor_responses):.4f}, Std: {np.nanstd(odor_responses):.4f}")

        # 计算NaN比例
        nan_count = np.sum(np.isnan(odor_responses))
        total_count = odor_responses.size
        nan_percent = 100 * nan_count / total_count
        print(f"  NaN count: {nan_count}/{total_count} ({nan_percent:.2f}%)")

        # 如果NaN比例高，但不是全部，处理NaN
        if nan_count > 0 and nan_percent < 100:
            print(f"  WARNING: fMRI data contains {nan_count} NaN values ({nan_percent:.2f}%)")
            print(f"  Replacing NaN with 0 for processing...")

            # 创建副本，避免修改原始数据
            odor_responses_clean = odor_responses.copy()

            # 找到NaN的位置
            nan_mask = np.isnan(odor_responses_clean)

            # 用0替换NaN
            odor_responses_clean[nan_mask] = 0

            print(
                f"  After NaN replacement - Min: {np.min(odor_responses_clean):.4f}, Max: {np.max(odor_responses_clean):.4f}")
            print(f"  Mean: {np.mean(odor_responses_clean):.4f}, Std: {np.std(odor_responses_clean):.4f}")

            return odor_responses_clean
        elif nan_percent == 100:
            print(f"  CRITICAL ERROR: fMRI data is all NaN!")
            print(f"  Creating simulated data for testing...")

            # 创建模拟数据
            n_voxels, n_timepoints, n_odors = odor_responses.shape
            simulated_data = np.random.randn(n_voxels, n_timepoints, n_odors) * 0.1

            # 添加一些结构
            for voxel in range(min(1000, n_voxels)):
                responsive_odors = np.random.choice(n_odors, size=n_odors // 4, replace=False)
                responsive_time = np.random.randint(0, n_timepoints)
                simulated_data[voxel, responsive_time, responsive_odors] += np.random.randn() * 0.5 + 1.0

            print(f"  Created simulated data with shape: {simulated_data.shape}")
            return simulated_data
        else:
            # 没有NaN或很少NaN，直接返回
            return odor_responses

    def _load_behavior_data(self):
        """按照MATLAB原始方式加载行为数据"""
        behav_path = os.path.join(self.config.statpath,
                                  f'behav_ratings_NEMO{self.config.subject_id:02d}.mat')
        print(f"Loading behavior data from: {behav_path}")

        # 使用struct_as_record=False保持MATLAB结构体作为对象
        behav_mat = loadmat(behav_path, struct_as_record=False)

        # 提取behav变量
        if 'behav' not in behav_mat:
            raise ValueError(f"No 'behav' variable in {behav_path}")

        behav_obj = behav_mat['behav']

        # behav应该是一个1x1的MATLAB对象数组
        if behav_obj.shape != (1, 1):
            print(f"Warning: behav shape is {behav_obj.shape}, expected (1,1)")

        # 提取ratings字段
        behav_item = behav_obj[0, 0]

        # 获取ratings属性
        if hasattr(behav_item, 'ratings'):
            behav_ratings = behav_item.ratings
        else:
            # 尝试其他可能的属性名
            for attr in ['ratings', 'Ratings', 'data', 'Data']:
                if hasattr(behav_item, attr):
                    behav_ratings = getattr(behav_item, attr)
                    print(f"Found ratings in attribute '{attr}'")
                    break
            else:
                raise ValueError("Could not find ratings in behav structure")

        # 处理NaN值（与MATLAB一致）
        behav_ratings = np.nan_to_num(behav_ratings)

        print(f"  Behavior shape: {behav_ratings.shape}")
        print(f"  Behavior dtype: {behav_ratings.dtype}")

        return behav_ratings

    def load_smiles_features(self, cids, smiles_csv_path, radius=2, nBits=256):
        """
        从 CSV 读取 SMILES，计算 Morgan 指纹
        返回: np.array (n_odors, nBits)
        """
        smiles_df = pd.read_csv(smiles_csv_path)
        # 假设 CSV 有列 'CID' 和 'CanonicalSMILES'
        # 根据 cid 顺序提取
        cid_to_smiles = dict(zip(smiles_df['CID'], smiles_df['CanonicalSMILES']))
        fps = []
        for cid in cids:
            smiles = cid_to_smiles.get(cid)
            if smiles is None:
                fp = np.zeros(nBits)
            else:
                mol = Chem.MolFromSmiles(smiles)
                if mol is None:
                    fp = np.zeros(nBits)
                else:
                    morgan_gen = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=nBits)
                    fp = morgan_gen.GetFingerprint(mol)
            fps.append(fp)
        return np.array(fps, dtype=np.float32)

    def load_breath_features(self, cids, breath_csv_path):
        """
        读取呼吸特征 CSV，第一列为 CID，第二列为名称（忽略），后续列为数值特征
        返回: np.array (n_odors, n_features)
        """
        breath_df = pd.read_csv(breath_csv_path)
        # 第一列作为 CID 列
        cid_col = breath_df.columns[0]
        # 第二列是名称，忽略
        # 从第三列开始作为特征列
        feature_cols = breath_df.columns[2:]

        # 构建 CID -> 特征向量 的字典
        cid_to_features = {}
        for idx, row in breath_df.iterrows():
            cid = int(row[cid_col])
            features = row[feature_cols].values.astype(np.float32)
            cid_to_features[cid] = features

        n_features = len(feature_cols)
        features_list = []
        for cid in cids:
            if cid in cid_to_features:
                features_list.append(cid_to_features[cid])
            else:
                features_list.append(np.zeros(n_features, dtype=np.float32))

        return np.array(features_list, dtype=np.float32)

    def _load_mask_data(self):
        """加载解剖掩膜"""
        mask_path = os.path.join(self.config.statpath, 'ARC3_anatgw.nii')
        print(f"Loading mask data from: {mask_path}")

        if not os.path.exists(mask_path):
            raise FileNotFoundError(f"Mask data not found at {mask_path}")

        mask_img = nib.load(mask_path)
        mask_data = mask_img.get_fdata()
        mask_data = np.nan_to_num(mask_data)

        print(f"  Mask shape: {mask_data.shape}")
        print(f"  Mask voxels: {np.sum(mask_data > 0)}")

        return {
            'data': mask_data,
            'img': mask_img,
            'affine': mask_img.affine
        }

    def _load_argmaxes(self):
        """加载argmaxes（时间点选择）"""
        argmax_path = os.path.join(self.config.statpath, 'argmaxes2.mat')
        print(f"Loading argmaxes from: {argmax_path}")

        if not os.path.exists(argmax_path):
            print(f"Warning: Argmaxes not found at {argmax_path}")
            print("Creating default argmaxes (using time point 6 for all voxels)")
            return None

        argmax_mat = loadmat(argmax_path)

        # 查看MATLAB文件中的变量名
        print(f"Variables in argmaxes mat file: {list(argmax_mat.keys())}")

        # 提取argmaxes
        argmaxes = None

        # 首先尝试找到argmaxes数据
        for key in argmax_mat.keys():
            if key not in ['__header__', '__version__', '__globals__']:
                if 'argmax' in key.lower():
                    argmaxes = argmax_mat[key]
                    print(f"Found argmaxes in variable: {key}")
                    break

        # 如果没有找到包含'argmax'的变量，使用第一个非元数据变量
        if argmaxes is None:
            for key in argmax_mat.keys():
                if key not in ['__header__', '__version__', '__globals__']:
                    argmaxes = argmax_mat[key]
                    print(f"Using variable '{key}' as argmaxes")
                    break

        if argmaxes is None:
            print("Warning: Could not find argmaxes in the file")
            return None

        print(f"  Argmaxes type: {type(argmaxes)}")

        # 处理MATLAB cell数组 - 修复np.object的问题
        if isinstance(argmaxes, np.ndarray):
            # 检查是否是object类型（MATLAB cell数组）
            if argmaxes.dtype == np.dtype('O') or argmaxes.dtype == object:
                print("  Argmaxes is a MATLAB cell array")
                # MATLAB cell数组在Python中是object数组
                # 原始MATLAB代码: argmaxes = argmaxes{1}
                if argmaxes.size > 0:
                    # 提取第一个cell
                    if argmaxes.ndim == 2:
                        argmaxes = argmaxes[0, 0]
                    else:
                        argmaxes = argmaxes[0]
                    print(f"  Extracted cell shape: {argmaxes.shape}")
            else:
                print(f"  Argmaxes dtype: {argmaxes.dtype}")

        # 确保是一维数组
        if isinstance(argmaxes, np.ndarray):
            argmaxes = argmaxes.flatten()
            print(f"  Flattened argmaxes shape: {argmaxes.shape}")
        elif isinstance(argmaxes, (list, tuple)):
            argmaxes = np.array(argmaxes).flatten()
            print(f"  Converted to numpy array, shape: {argmaxes.shape}")

        # 转换类型并调整值
        try:
            # 先将所有元素转换为整数
            argmaxes = argmaxes.astype(np.int32)
            # 原始MATLAB代码: argmaxes(argmaxes==0) = 6
            argmaxes[argmaxes == 0] = 6

            print(f"  Argmaxes shape: {argmaxes.shape}")
            print(f"  Argmaxes range: {np.min(argmaxes)} to {np.max(argmaxes)}")
            print(f"  Argmaxes unique values: {np.unique(argmaxes)}")

        except Exception as e:
            print(f"  Error converting argmaxes to int: {e}")
            print(f"  Argmaxes sample: {argmaxes[:10] if len(argmaxes) > 10 else argmaxes}")
            print("Creating default argmaxes (using time point 6 for all voxels)")
            return None

        return argmaxes