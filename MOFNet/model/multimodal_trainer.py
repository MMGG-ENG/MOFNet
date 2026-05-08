import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import KFold
import numpy as np
from torch_geometric.loader import DataLoader as PyGDataLoader
from torch_geometric.data import Batch, Data

from model.multimodal_model import MultiModalModel


class MultiModalTrainer:
    def __init__(self, config, graph_list, pos_list, behav_features, fmri_targets, smiles_features, breath_features):
        self.config = config
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.graph_list = graph_list
        self.pos_list = pos_list
        self.behav_features = torch.tensor(behav_features, dtype=torch.float32)
        self.fmri_targets = torch.tensor(fmri_targets, dtype=torch.float32)
        self.n_samples = len(graph_list)
        self.n_voxels = fmri_targets.shape[1]
        self.smiles_features = torch.tensor(smiles_features, dtype=torch.long)
        self.breath_features = torch.tensor(breath_features, dtype=torch.float32)

    def _collate_graph(self, indices):
        graphs = [self.graph_list[i] for i in indices]
        for g in graphs:
            if g.edge_index.dtype != torch.long:
                g.edge_index = g.edge_index.long()
        return Batch.from_data_list(graphs)

    def _collate_pos(self, indices):
        pos_list = [self.pos_list[i] for i in indices]
        return Batch.from_data_list(pos_list)

    def _create_batches(self, indices, batch_size, shuffle=True):
        indices = list(indices)
        if shuffle:
            np.random.shuffle(indices)
        return [indices[i:i+batch_size] for i in range(0, len(indices), batch_size)]

    def _create_validation_split(self, train_indices, val_ratio=0.2):
        if len(train_indices) < 5:
            return []
        n_val = max(1, int(len(train_indices) * val_ratio))
        return np.random.choice(train_indices, size=n_val, replace=False).tolist()

    def train_loocv(self, ablation=None):
        """
        留一法交叉验证
        ablation: None (完整模型), 'mol', 'behav', 'breath'
        """
        n_samples = self.n_samples
        n_voxels = self.n_voxels
        n_features = self.behav_features.shape[1]

        all_preds = np.zeros((n_samples, n_voxels))
        all_true = np.zeros((n_samples, n_voxels))

        for test_idx in range(n_samples):
            print(f"  LOOCV fold {test_idx+1}/{n_samples} (ablation: {ablation})")
            train_indices = [i for i in range(n_samples) if i != test_idx]
            val_indices = self._create_validation_split(train_indices)

            train_batches = self._create_batches(train_indices, self.config.mm_dl_params['batch_size'], shuffle=True)
            val_batches = self._create_batches(val_indices, self.config.mm_dl_params['batch_size'], shuffle=False)

            # 根据消融类型设置开关
            disable_mol = (ablation == 'mol')
            disable_behav = (ablation == 'behav')
            disable_breath = (ablation == 'breath')

            model = MultiModalModel(
                self.config,
                behav_input_dim=self.behav_features.shape[1],
                n_voxels=n_voxels,
                breath_feat_dim=self.breath_features.shape[1],
                disable_mol=disable_mol,
                disable_behav=disable_behav,
                disable_breath=disable_breath
            ).to(self.device)

            optimizer = optim.Adam(model.parameters(), lr=self.config.mm_dl_params['learning_rate'])
            criterion = nn.MSELoss()

            best_val_loss = float('inf')
            patience_counter = 0
            best_state = None

            for epoch in range(self.config.mm_dl_params['n_epochs']):
                model.train()
                train_loss = 0.0
                for batch_idx in train_batches:
                    graph_batch = self._collate_graph(batch_idx).to(self.device)
                    pos_batch = self._collate_pos(batch_idx).to(self.device)
                    behav_batch = self.behav_features[batch_idx].to(self.device)
                    target_batch = self.fmri_targets[batch_idx].to(self.device)
                    smiles_batch = self.smiles_features[batch_idx].to(self.device)
                    breath_batch = self.breath_features[batch_idx].to(self.device)

                    optimizer.zero_grad()
                    pred = model(graph_batch, pos_batch, behav_batch, smiles_batch, breath_batch)
                    loss = criterion(pred, target_batch)
                    loss.backward()
                    optimizer.step()
                    train_loss += loss.item() * len(batch_idx)
                train_loss /= len(train_indices)

                if val_indices:
                    model.eval()
                    val_loss = 0.0
                    with torch.no_grad():
                        for batch_idx in val_batches:
                            graph_batch = self._collate_graph(batch_idx).to(self.device)
                            pos_batch = self._collate_pos(batch_idx).to(self.device)
                            behav_batch = self.behav_features[batch_idx].to(self.device)
                            target_batch = self.fmri_targets[batch_idx].to(self.device)
                            smiles_batch = self.smiles_features[batch_idx].to(self.device)
                            breath_batch = self.breath_features[batch_idx].to(self.device)
                            pred = model(graph_batch, pos_batch, behav_batch, smiles_batch, breath_batch)
                            loss = criterion(pred, target_batch)
                            val_loss += loss.item() * len(batch_idx)
                    val_loss /= len(val_indices)

                    if val_loss < best_val_loss:
                        best_val_loss = val_loss
                        patience_counter = 0
                        best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                    else:
                        patience_counter += 1
                        if patience_counter >= self.config.mm_dl_params['early_stop_patience']:
                            print(f"      Early stopping at epoch {epoch+1}")
                            break
                else:
                    best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

                if (epoch+1) % 10 == 0 or epoch == 0:
                    print(f"      Epoch {epoch+1}: train_loss={train_loss:.6f}")

            if best_state is not None:
                model.load_state_dict(best_state)
            model.eval()
            test_batch = [test_idx]
            with torch.no_grad():
                graph_batch = self._collate_graph(test_batch).to(self.device)
                pos_batch = self._collate_pos(test_batch).to(self.device)
                behav_batch = self.behav_features[test_batch].to(self.device)
                smiles_batch = self.smiles_features[test_batch].to(self.device)
                breath_batch = self.breath_features[test_batch].to(self.device)
                pred = model(graph_batch, pos_batch, behav_batch, smiles_batch, breath_batch)
                all_preds[test_idx, :] = pred.cpu().numpy()
                all_true[test_idx, :] = self.fmri_targets[test_idx].numpy()

        corr_per_voxel = np.zeros(n_voxels)
        for v in range(n_voxels):
            true_v = all_true[:, v]
            pred_v = all_preds[:, v]
            mask = ~(np.isnan(true_v) | np.isnan(pred_v))
            if np.sum(mask) > 2:
                corr_per_voxel[v] = np.corrcoef(true_v[mask], pred_v[mask])[0, 1]
            else:
                corr_per_voxel[v] = np.nan

        placeholder_train = np.full((n_voxels, n_features, n_samples), np.nan)
        placeholder_lambda = np.full((n_voxels, n_samples), np.nan)
        results = {
            'test_cell': all_true.T,
            'pred_cell': all_preds.T,
            'train_cell': placeholder_train,
            'lambda_mat': placeholder_lambda,
            'corr_voxel': corr_per_voxel
        }
        return results

    def train_kfold(self, n_splits=5, ablation=None):
        """
        K折交叉验证（已修正参数传递）
        """
        kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)
        all_preds = np.zeros((self.n_samples, self.n_voxels))
        all_true = np.zeros((self.n_samples, self.n_voxels))

        for fold, (train_idx, val_idx) in enumerate(kf.split(np.arange(self.n_samples))):
            print(f"  Fold {fold+1}/{n_splits} (ablation: {ablation})")
            train_batches = self._create_batches(train_idx, self.config.mm_dl_params['batch_size'], shuffle=True)
            val_batches = self._create_batches(val_idx, self.config.mm_dl_params['batch_size'], shuffle=False)

            disable_mol = (ablation == 'mol')
            disable_behav = (ablation == 'behav')
            disable_breath = (ablation == 'breath')

            model = MultiModalModel(
                self.config,
                behav_input_dim=self.behav_features.shape[1],
                n_voxels=self.n_voxels,
                breath_feat_dim=self.breath_features.shape[1],
                disable_mol=disable_mol,
                disable_behav=disable_behav,
                disable_breath=disable_breath
            ).to(self.device)

            optimizer = optim.Adam(model.parameters(), lr=self.config.mm_dl_params['learning_rate'])
            criterion = nn.MSELoss()

            best_val_loss = float('inf')
            patience_counter = 0
            best_state = None

            for epoch in range(self.config.mm_dl_params['n_epochs']):
                model.train()
                train_loss = 0.0
                for batch_idx in train_batches:
                    graph_batch = self._collate_graph(batch_idx).to(self.device)
                    pos_batch = self._collate_pos(batch_idx).to(self.device)
                    behav_batch = self.behav_features[batch_idx].to(self.device)
                    target_batch = self.fmri_targets[batch_idx].to(self.device)
                    smiles_batch = self.smiles_features[batch_idx].to(self.device)
                    breath_batch = self.breath_features[batch_idx].to(self.device)

                    optimizer.zero_grad()
                    pred = model(graph_batch, pos_batch, behav_batch, smiles_batch, breath_batch)
                    loss = criterion(pred, target_batch)
                    loss.backward()
                    optimizer.step()
                    train_loss += loss.item() * len(batch_idx)
                train_loss /= len(train_idx)

                model.eval()
                val_loss = 0.0
                with torch.no_grad():
                    for batch_idx in val_batches:
                        graph_batch = self._collate_graph(batch_idx).to(self.device)
                        pos_batch = self._collate_pos(batch_idx).to(self.device)
                        behav_batch = self.behav_features[batch_idx].to(self.device)
                        target_batch = self.fmri_targets[batch_idx].to(self.device)
                        smiles_batch = self.smiles_features[batch_idx].to(self.device)
                        breath_batch = self.breath_features[batch_idx].to(self.device)
                        pred = model(graph_batch, pos_batch, behav_batch, smiles_batch, breath_batch)
                        loss = criterion(pred, target_batch)
                        val_loss += loss.item() * len(batch_idx)
                val_loss /= len(val_idx)

                print(f"    Epoch {epoch+1}: train_loss={train_loss:.4f}, val_loss={val_loss:.4f}")

                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    patience_counter = 0
                    best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                else:
                    patience_counter += 1
                    if patience_counter >= self.config.mm_dl_params['early_stop_patience']:
                        print(f"    Early stopping at epoch {epoch+1}")
                        break

            model.load_state_dict(best_state)
            model.eval()
            for batch_idx in val_batches:
                graph_batch = self._collate_graph(batch_idx).to(self.device)
                pos_batch = self._collate_pos(batch_idx).to(self.device)
                behav_batch = self.behav_features[batch_idx].to(self.device)
                smiles_batch = self.smiles_features[batch_idx].to(self.device)
                breath_batch = self.breath_features[batch_idx].to(self.device)
                pred = model(graph_batch, pos_batch, behav_batch, smiles_batch, breath_batch)
                all_preds[batch_idx, :] = pred.cpu().numpy()
                all_true[batch_idx, :] = self.fmri_targets[batch_idx].numpy()

        # 计算相关系数（与 LOOCV 相同）
        corr_per_voxel = np.zeros(self.n_voxels)
        for v in range(self.n_voxels):
            true_v = all_true[:, v]
            pred_v = all_preds[:, v]
            mask = ~(np.isnan(true_v) | np.isnan(pred_v))
            if np.sum(mask) > 2:
                corr_per_voxel[v] = np.corrcoef(true_v[mask], pred_v[mask])[0, 1]
        results = {
            'test_cell': all_true.T,
            'pred_cell': all_preds.T,
            'corr_voxel': corr_per_voxel
        }
        return results

    def _create_validation_split(self, train_indices, val_ratio=0.2):
        """从训练索引中随机划分验证集，返回验证集索引（可为空）"""
        if len(train_indices) < 5:
            return []  # 样本太少时不使用验证集
        n_val = max(1, int(len(train_indices) * val_ratio))
        val_indices = np.random.choice(train_indices, size=n_val, replace=False).tolist()
        return val_indices

    def _create_batches(self, indices, batch_size, shuffle=True):
        """
        将样本索引列表划分为批次
        Args:
            indices: list of int, 样本索引
            batch_size: int, 批次大小
            shuffle: bool, 是否打乱顺序
        Returns:
            list of list, 每个子列表是一个批次的索引
        """
        indices = list(indices)
        if shuffle:
            np.random.shuffle(indices)
        batches = [indices[i:i + batch_size] for i in range(0, len(indices), batch_size)]
        return batches


