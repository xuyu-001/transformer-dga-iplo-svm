# 重建六类划分

两个训练来源分别是 IEEE DataPort 的 DGA dataset 和 Gitee 的 TransformerFaultDiagnoser。按下列步骤整理，可以得到训练用的 1,019 条记录和固定测试用的 70 条记录。文件路径相对于仓库根目录。

1. 从 [IEEE DataPort · DGA dataset](https://doi.org/10.21227/27vy-h479) 获取 `DGA_train.xlsx`、`DGA_test_unseen.xlsx` 和 `IEC_TC_10_data.xlsx`，放到 `data/ieee_584_70_49/`。
2. 从 [TransformerFaultDiagnoser](https://gitee.com/lcoy/transformer-fault-diagnoser) 获取 `DGA_data.xlsx`，放在 `data/additional/gitee_transformer_fault_diagnoser/`。这部分原始测量数据没有单列许可，请从原出处获取。
3. 按以下顺序生成划分。第一步核对字段并处理冲突；第二步去除补充来源的冲突和重复气体向量；最后将 T1、T2 统一映射为中低温过热。

```bash
python scripts/prepare_ieee_584_70_49.py
python scripts/prepare_additional_dga.py
python scripts/prepare_combined_6class.py
python run.py --seed 11
```

目录中的 `transformer_dga_ieee_201.csv` 仅用于筛查与早期公开样本重合的五气体向量。它取自 Enwen Li（2019），只保留五列浓度，原始作品按 CC BY 4.0 发布。[数据来源及署名](https://doi.org/10.21227/h8g0-8z59) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

生成后可用 [划分记录](data/split.json) 核对数量、类别分布及文件哈希。相同五气体向量在交叉验证中分到同一折，但历史固定测试与训练仍有一个向量重合。
