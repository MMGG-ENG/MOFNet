import os
import time
import pandas as pd
import biotite.database.pubchem as pubchem

# ====== 配置区域 ======
excel_path = r"C:\Users\qq200\Desktop\小论文3\数据集\fMRI\NEMO_scripts-master\NEMO_scripts-master\Data\Behavioral\odor_names.xlsx"
cid_column_name = "CID_NEMO"
output_dir = "pubchem_data"
delay_seconds = 1
# ======================

os.makedirs(output_dir, exist_ok=True)

# 读取 Excel 提取 CID 列表
df = pd.read_excel(excel_path, header=0)
cids = df[cid_column_name].dropna().tolist()
cids = [int(cid) for cid in cids]
print(f"共找到 {len(cids)} 个 CID")

# ----- 新增：读取已有 SMILES 记录，用于去重 -----
smiles_csv = os.path.join(output_dir, "canonical_smiles.csv")
existing_smiles = set()
if os.path.exists(smiles_csv):
    existing_df = pd.read_csv(smiles_csv)
    if "CanonicalSMILES" in existing_df.columns:
        existing_smiles = set(existing_df["CanonicalSMILES"].dropna().astype(str))
    print(f"已从 {smiles_csv} 加载 {len(existing_smiles)} 个已有 SMILES")

# 用于存储本批次新增的记录（不重复）
new_records = []

for i, cid in enumerate(cids, 1):
    print(f"\n[{i}/{len(cids)}] 处理 CID: {cid}")

    try:
        # 1. 获取 1D 规范 SMILES
        smiles = pubchem.fetch_property(cid, "CanonicalSMILES")

        # ----- 去重判断：如果 SMILES 已存在（历史或本批次），则跳过该 CID -----
        if smiles in existing_smiles:
            print(f"   ⏭️  SMILES '{smiles}' 已存在，跳过 CID {cid}")
            continue

        # 2. 记录到本批次新增列表，并更新集合（避免本批次内重复）
        new_records.append({"CID": cid, "CanonicalSMILES": smiles})
        existing_smiles.add(smiles)  # 加入集合，防止同一批次内再次出现相同 SMILES
        print(f"   ✅ 获取到新 SMILES: {smiles}")

        # 3. 下载 2D SDF
        pubchem.fetch(cid, "sdf", output_dir, as_structural_formula=True)
        original_path = os.path.join(output_dir, f"{cid}.sdf")
        new_path_2d = os.path.join(output_dir, f"{cid}_2d.sdf")
        if os.path.exists(original_path):
            os.rename(original_path, new_path_2d)
            print(f"   2D SDF 已保存为: {new_path_2d}")

        # 4. 下载 3D SDF
        pubchem.fetch(cid, "sdf", output_dir)
        original_path = os.path.join(output_dir, f"{cid}.sdf")
        new_path_3d = os.path.join(output_dir, f"{cid}_3d.sdf")
        if os.path.exists(original_path):
            os.rename(original_path, new_path_3d)
            print(f"   3D SDF 已保存为: {new_path_3d}")

    except Exception as e:
        print(f"   ❌ CID {cid} 下载失败: {e}")

    time.sleep(delay_seconds)

# ----- 保存新增的 SMILES 记录（不覆盖原有文件）-----
if new_records:
    new_df = pd.DataFrame(new_records)
    if os.path.exists(smiles_csv):
        # 文件已存在：追加模式，不写表头
        new_df.to_csv(smiles_csv, mode='a', header=False, index=False)
        print(f"\n✅ 已将 {len(new_records)} 条新 SMILES 追加到 {smiles_csv}")
    else:
        # 文件不存在：新建并写表头
        new_df.to_csv(smiles_csv, index=False)
        print(f"\n✅ 已创建 {smiles_csv}，共保存 {len(new_records)} 条 SMILES")
else:
    print("\n✅ 没有新的 SMILES 需要保存，CSV 文件未变化")