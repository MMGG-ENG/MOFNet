"""
模型训练模块
"""

import numpy as np
from sklearn.linear_model import Ridge, RidgeCV, Lasso, ElasticNet
from sklearn.model_selection import KFold
import warnings

warnings.filterwarnings('ignore')


class ModelTrainer:
    """模型训练类"""

    def __init__(self, config):
        self.config = config

    def train_encoding_model(self, fmri_data, behav_data):
        """训练编码模型（LOOCV）"""
        print("\n" + "=" * 60)
        print("Step 4: Training Encoding Model")
        print("=" * 60)

        n_voxels = fmri_data['selected_responses'].shape[0]
        n_odors = fmri_data['selected_responses'].shape[1]
        n_features = behav_data.shape[1]

        print(f"Training model for {n_voxels} voxels, {n_odors} odors, {n_features} features")

        # 初始化存储数组
        results = self._initialize_results(n_voxels, n_odors, n_features)

        # 留一交叉验证
        for odor_idx in range(n_odors):
            if odor_idx % 5 == 0:
                print(f"  Processing fold {odor_idx + 1}/{n_odors}")

            fold_results = self._process_fold(
                fmri_data['selected_responses'],
                behav_data,
                odor_idx,
                n_voxels
            )

            # 存储结果
            results['test_cell'][:, odor_idx] = fold_results['y_test']
            results['pred_cell'][:, odor_idx] = fold_results['predictions']
            results['train_cell'][:, :, odor_idx] = fold_results['weights']

            if fold_results['lambda'] is not None:
                results['lambda_mat'][:, odor_idx] = fold_results['lambda']

        print("Model training completed!")

        return results

    def _initialize_results(self, n_voxels, n_odors, n_features):
        """初始化结果存储数组"""
        return {
            'test_cell': np.zeros((n_voxels, n_odors)),
            'pred_cell': np.zeros((n_voxels, n_odors)),
            'train_cell': np.zeros((n_voxels, n_features, n_odors)),
            'lambda_mat': np.zeros((n_voxels, n_odors))
        }

    def _process_fold(self, fmri_responses, behav_data, test_idx, n_voxels):
        """处理单个交叉验证折叠"""
        # 创建训练/测试掩膜
        test_mask = np.zeros(behav_data.shape[0], dtype=bool)
        test_mask[test_idx] = True
        train_mask = ~test_mask

        # 分割数据
        X_train = behav_data[train_mask, :]
        X_test = behav_data[test_mask, :].reshape(1, -1)
        y_train_all = fmri_responses[:, train_mask].T  # odors x voxels
        y_test = fmri_responses[:, test_idx]

        # 归一化（如果需要）
        if self.config.normalize_vox:
            y_train_norm, y_test_norm, y_mean, y_std = self._normalize_responses(
                y_train_all, y_test
            )
        else:
            y_train_norm = y_train_all
            y_test_norm = y_test

        # 训练每个体素
        predictions = np.zeros(n_voxels)
        weights = np.zeros((n_voxels, X_train.shape[1]))
        lambdas = np.zeros(n_voxels) if self.config.cross_val_regul else None

        for voxel_idx in range(n_voxels):
            y_train_voxel = y_train_norm[:, voxel_idx]

            # 跳过无变化的体素
            if np.std(y_train_voxel) == 0:
                continue

            # 训练模型
            voxel_results = self._train_voxel_model(
                X_train, y_train_voxel, X_test, voxel_idx
            )

            predictions[voxel_idx] = voxel_results['prediction']
            weights[voxel_idx, :] = voxel_results['weights']

            if self.config.cross_val_regul:
                lambdas[voxel_idx] = voxel_results['lambda']

        return {
            'y_test': y_test,
            'predictions': predictions,
            'weights': weights,
            'lambda': lambdas
        }

    def _normalize_responses(self, y_train, y_test):
        """归一化体素响应"""
        y_mean = np.mean(y_train, axis=0)
        y_std = np.std(y_train, axis=0)
        y_std[y_std == 0] = 1  # 避免除以零

        y_train_norm = (y_train - y_mean) / y_std
        y_test_norm = (y_test - y_mean) / y_std

        return y_train_norm, y_test_norm, y_mean, y_std

    def _train_voxel_model(self, X_train, y_train, X_test, voxel_idx):
        """训练单个体素的模型"""
        # 选择正则化方法
        if self.config.regul == 2:  # 岭回归
            return self._train_ridge_model(X_train, y_train, X_test, voxel_idx)
        elif self.config.regul == 1:  # Lasso
            return self._train_lasso_model(X_train, y_train, X_test, voxel_idx)
        elif self.config.regul == 1.5:  # Elastic Net
            return self._train_elasticnet_model(X_train, y_train, X_test, voxel_idx)
        else:  # 无正则化
            return self._train_linear_model(X_train, y_train, X_test)

    def _train_ridge_model(self, X_train, y_train, X_test, voxel_idx):
        """训练岭回归模型"""
        if self.config.cross_val_regul:
            # 交叉验证选择lambda
            lambda_val = self._cross_validate_lambda(X_train, y_train)
        else:
            lambda_val = self.config.lambda_val

        # 训练模型
        model = Ridge(alpha=lambda_val, fit_intercept=False, random_state=42)
        model.fit(X_train, y_train)

        # 预测
        prediction = model.predict(X_test)[0]

        return {
            'prediction': prediction,
            'weights': model.coef_,
            'lambda': lambda_val if self.config.cross_val_regul else None
        }

    def _cross_validate_lambda(self, X_train, y_train, cv_folds=4):
        """交叉验证选择正则化参数"""
        best_score = -np.inf
        best_lambda = self.config.lambda_val

        for lambda_val in self.config.krange:
            model = Ridge(alpha=lambda_val, fit_intercept=False)

            # 简单K折交叉验证
            kf = KFold(n_splits=min(cv_folds, X_train.shape[0]))
            scores = []

            for train_idx, val_idx in kf.split(X_train):
                X_tr = X_train[train_idx, :]
                y_tr = y_train[train_idx]
                X_val = X_train[val_idx, :]
                y_val = y_train[val_idx]

                model.fit(X_tr, y_tr)
                score = model.score(X_val, y_val)
                scores.append(score)

            avg_score = np.mean(scores)

            if avg_score > best_score:
                best_score = avg_score
                best_lambda = lambda_val

        return best_lambda

    def _train_lasso_model(self, X_train, y_train, X_test):
        """训练Lasso模型"""
        model = Lasso(alpha=self.config.lambda_val, fit_intercept=False,
                      random_state=42, max_iter=10000)
        model.fit(X_train, y_train)

        prediction = model.predict(X_test)[0]

        return {
            'prediction': prediction,
            'weights': model.coef_,
            'lambda': self.config.lambda_val
        }

    def _train_elasticnet_model(self, X_train, y_train, X_test):
        """训练Elastic Net模型"""
        model = ElasticNet(alpha=self.config.lambda_val, l1_ratio=0.5,
                           fit_intercept=False, random_state=42, max_iter=10000)
        model.fit(X_train, y_train)

        prediction = model.predict(X_test)[0]

        return {
            'prediction': prediction,
            'weights': model.coef_,
            'lambda': self.config.lambda_val
        }

    def _train_linear_model(self, X_train, y_train, X_test):
        """训练普通线性回归（无正则化）"""
        # 使用伪逆求解
        weights = np.linalg.pinv(X_train.T @ X_train) @ X_train.T @ y_train
        prediction = X_test @ weights

        return {
            'prediction': prediction[0],
            'weights': weights,
            'lambda': None
        }