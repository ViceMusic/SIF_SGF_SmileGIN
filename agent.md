# 调整模式如下：

## 保留工作流为：

### 通用Util文件夹下一个文件

SMILES的数据集（分成两种任务，分别有SIF和SGF的文件），首先保留第一个python内置筛选逻辑，保留原本的筛选方法，并且支持在文件最上方的config中手动更改划分阈值。

### Graph_methods文件夹下两个文件

根据SMILE提取图结构的文件

根据上一个文件中提取图结构的方法，把csv数据集提取为可以被模型使用的结构

### feature_methods文件夹下一个文件

把SMILE转化为Avalon+MolFormer或者Avalon+MolT5的格式，这个根据传入参数决定

## Model文件夹

提供纯的SmileGIN和原本的SmilePrintGIN_1(更名为SmileGIN_concat)，两个文件

### Tools文件夹

一个文件，提供训练的接口函数

### Data文件夹

原本的四个csv，测试集随机保留五个，训练集随机保留两个，作为后续的验证那个

### 根目录下：

一个start文件，有config可以提供选择

* 使用纯GIN还是拼接GIN
* 拼接用的特征是什么（目前仅供选择Avalon+Mol的两种，未来可能扩展因此这里不要写死成字符串映射，保留扩展性）
* 训练几次（学习率等超参数在接口函数中设置）
* 结果json输出到什么地方