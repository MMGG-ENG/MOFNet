import torch
import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem
from torch_geometric.data import Data
from torch_geometric.utils import from_smiles  # 或手动构建
import os

def load_molecular_data(cid_list, data_dir, use_3d=True):
    graph_list = []
    pos_list = []
    for cid in cid_list:
        sdf_2d = os.path.join(data_dir, f"{cid}_2d.sdf")
        sdf_3d = os.path.join(data_dir, f"{cid}_3d.sdf")
        if not os.path.exists(sdf_2d) or (use_3d and not os.path.exists(sdf_3d)):
            # 创建占位数据
            graph_list.append(Data(x=torch.zeros((1,10)), edge_index=torch.empty((2,0))))
            pos_list.append(Data(pos=torch.zeros((1,3))))
            continue
        data = process_molecule(cid, sdf_2d, sdf_3d)
        graph_list.append(Data(x=data.x, edge_index=data.edge_index))
        pos_list.append(Data(pos=data.pos))
    return graph_list, pos_list

def mol_from_sdf(sdf_path, sanitize=True):
    """读取 SDF 文件返回 RDKit mol 对象"""
    supplier = Chem.SDMolSupplier(sdf_path, sanitize=sanitize)
    mol = supplier[0]
    if mol is None:
        raise ValueError(f"Failed to read {sdf_path}")
    return mol


def get_atom_features(mol):
    """
    为每个原子生成特征向量
    特征：原子序数 one-hot（前10种常见原子），或使用嵌入
    这里返回 torch.tensor (n_atoms, feat_dim)
    """
    # 常见原子序数：H, C, N, O, F, P, S, Cl, Br, I
    atomic_nums = [1, 6, 7, 8, 9, 15, 16, 17, 35, 53]
    atom_to_idx = {anum: i for i, anum in enumerate(atomic_nums)}
    feat_dim = len(atomic_nums)
    atom_feats = []
    for atom in mol.GetAtoms():
        anum = atom.GetAtomicNum()
        if anum in atom_to_idx:
            one_hot = np.zeros(feat_dim)
            one_hot[atom_to_idx[anum]] = 1
        else:
            # 未知原子用全0
            one_hot = np.zeros(feat_dim)
        atom_feats.append(one_hot)
    return torch.tensor(atom_feats, dtype=torch.float)


def get_edge_index(mol):
    """返回边索引 (2, n_edges)"""
    edges = []
    for bond in mol.GetBonds():
        i = bond.GetBeginAtomIdx()
        j = bond.GetEndAtomIdx()
        edges.append([i, j])
        edges.append([j, i])  # 无向图
    if not edges:
        return torch.empty((2, 0), dtype=torch.long)
    edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
    return edge_index


def get_positions(mol):
    """返回 3D 坐标 (n_atoms, 3)"""
    conf = mol.GetConformer()
    pos = conf.GetPositions()
    return torch.tensor(pos, dtype=torch.float)


def process_molecule(cid, sdf_2d_path, sdf_3d_path):
    """从2D SDF构建图，从3D SDF提取坐标"""
    # 2D 图
    mol_2d = mol_from_sdf(sdf_2d_path, sanitize=True)
    x = get_atom_features(mol_2d)  # (n_atoms, feat_dim)
    edge_index = get_edge_index(mol_2d)  # (2, n_edges)

    # 3D 坐标
    mol_3d = mol_from_sdf(sdf_3d_path, sanitize=False)  # 3D 构象无需 sanitize
    pos = get_positions(mol_3d)  # (n_atoms, 3)

    # 确保原子数一致
    assert x.size(0) == pos.size(0), "Atom count mismatch between 2D and 3D"

    data = Data(x=x, edge_index=edge_index, pos=pos)
    return data