# SmileGIN

这个项目现在保留了一条简化后的主流程，用来训练两类任务：

- `SIF`
- `SGF`

用户只需要准备 4 个 CSV，修改 `start.py` 中的配置，然后运行训练即可。

## 1. 准备数据

把 4 个数据文件放到你希望的位置，并在 [start.py](/d:/RA/SmileGIN/start.py) 里手动指定：

- `train_sif`
- `test_sif`
- `train_sgf`
- `test_sgf`

当前示例数据默认放在 [data](/d:/RA/SmileGIN/data)：

- [data/train_sif.csv](/d:/RA/SmileGIN/data/train_sif.csv)
- [data/test_sif.csv](/d:/RA/SmileGIN/data/test_sif.csv)
- [data/train_sgf.csv](/d:/RA/SmileGIN/data/train_sgf.csv)
- [data/test_sgf.csv](/d:/RA/SmileGIN/data/test_sgf.csv)

CSV 至少需要这些列：

- `id`
- `SMILES`
- `SIF_minutes`
- `SGF_minutes`
- `source_name`

## 2. 修改配置

在 [start.py](/d:/RA/SmileGIN/start.py) 中设置：

- 四个数据文件路径
- `model_type`
  可选 `SmileGIN` 或 `SmileGIN_concat`
- `feature_spec`
  当使用 `SmileGIN_concat` 时生效，当前可配置为 `Avalon + MolFormer` 或 `Avalon + MolT5`
- `runs`
- `output_json`

在 [util/methods.py](/d:/RA/SmileGIN/util/methods.py) 顶部可以修改：

- `SIF` 阈值
- `SGF` 阈值
- 最大分钟数过滤阈值
- 需要屏蔽的 `source_name`

## 3. 运行

在项目根目录执行：

```powershell
python start.py
```

训练完成后，结果会写入 `start.py` 中配置的 `output_json`。

## 4. 当前目录说明

- [util/methods.py](/d:/RA/SmileGIN/util/methods.py)：数据读取和基础筛选
- [graph_methods/smiles_graph.py](/d:/RA/SmileGIN/graph_methods/smiles_graph.py)：SMILES 转图结构
- [graph_methods/dataset_builder.py](/d:/RA/SmileGIN/graph_methods/dataset_builder.py)：CSV 转模型可用数据集
- [feature_methods/smiles_features.py](/d:/RA/SmileGIN/feature_methods/smiles_features.py)：拼接特征提取
- [model/SmileGIN.py](/d:/RA/SmileGIN/model/SmileGIN.py)：纯 GIN
- [model/SmileGIN_concat.py](/d:/RA/SmileGIN/model/SmileGIN_concat.py)：GIN + 特征拼接模型
- [tools/trainer.py](/d:/RA/SmileGIN/tools/trainer.py)：统一训练接口
- [start.py](/d:/RA/SmileGIN/start.py)：总入口

## 5. 关于 `is_monomer`

为了适配用户当前的使用习惯，项目里已经暂时去掉了 `is_monomer` 的自动筛选逻辑。

如果你的数据需要区分单体、二聚体或其他类型，请先由用户自己在数据预处理阶段完成筛选，再把处理后的 4 个 CSV 路径填入 `start.py`。
