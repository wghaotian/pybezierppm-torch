# bezierppm-torch

从 BezierPPM 3.0 的参数生成可微的耳廓网格。输入是 PyBezierPPM CSV 中的完整参数向量，输出是与上游 `get_point_cloud()` 顶点顺序一致的三维坐标，三角形索引由 `model.triangles` 提供。Blender 只在导出模板与独立对照验证时使用。常规前向、批量重建和反向传播使用 PyTorch。

在 18 组 Blender 对照姿态上，最大对应顶点偏差为 **0.0000344 mm**。双耳实测参数来自同一位受试者 P0001，另有默认和合成姿态。单线程 CPU 上全部 162 个参数的一次前向加反向中位耗时 **54.85 ms**。精度数字描述计算实现之间的一致性。

## 安装和首次导出

在这个目录运行以下命令安装工具包。开发时使用可编辑安装可以直接测试源码修改。建议使用独立虚拟环境。

```bash
python -m pip install -e .
```

导出环境需要可导入的 `bezierppm` 和 `bpy`。本项目的参考环境为 Python 3.11、PyBezierPPM 3.0、bpy 4.3.0、NumPy 1.26.4 和 PyTorch 2.5.1。上游的 `PPM.blend` 和 `PPM.csv` 由 PyBezierPPM 安装提供。资源的安装方式见 [PyBezierPPM](https://github.com/Any2HRTF/PPM/tree/d1ef6457787dc876c0d85be9a43d3cbbb15c35c8)。

```bash
python -m bezierppm_torch.export neutral.npz
bezierppm-mesh neutral.npz Prediction_Parameters_Left.csv left.obj
```

`neutral.npz` 在各受试者和姿态之间复用。OBJ 的坐标单位为毫米，面索引从 1 开始。Python API 的三角形索引从 0 开始。为右耳预测重建时仍输出模型的规范坐标，回到原始头部坐标需要对应样本的逆变换和镜像约定。

## Python API

```python
import torch
from bezierppm_torch import BezierPPM, read_parameters

model = BezierPPM.from_npz("neutral.npz")
values = read_parameters("Prediction_Parameters_Left.csv", model.parameter_names)
p = torch.tensor(values, dtype=model.default_parameters.dtype, requires_grad=True)
vertices = model(p)                       # (8022, 3)
faces = model.triangles                   # (15789, 3)
target = model(model.default_parameters).detach()
loss = (vertices - target).square().sum(dim=-1).mean()  # mm²，演示用的模板目标
gradient, = torch.autograd.grad(loss, p)  # 与 model.parameter_names 同序
```

`model.default_parameters` 保存上游默认值。新建优化变量时用 `model.default_parameters.detach().clone().requires_grad_()`，避免把默认缓冲区本身交给优化器。将调整后的具名向量写回 CSV 可调用 `write_parameters(new_path, model.parameter_names, p.detach().cpu().numpy())`（从 `bezierppm_torch` 导入）。输入形状支持 `(162,)` 和 `(..., 162)`，批量前缀会保留到输出。输入与模型须有相同的浮点类型和设备。默认用 float64 做参考对照；可通过 `model.to(device=..., dtype=...)` 一起迁移浮点缓冲区。批量前向逐项计算，因此训练时请按可用内存选择 batch size。

## 参数与坐标

| 参数组 | 数值字段 | 语义 |
|---|---:|---|
| Parent | 10 | 局部平移 XYZ、四元数 WXYZ、独立缩放 XYZ |
| 九根控制骨的 Start 和 End | 126 | 每个端点 3 个局部平移和 4 个四元数分量 |
| 九根 Bendy 骨 | 9 | 每根一个 Scale All |
| 相对形状键 | 17 | 每个解剖形状键一个权重 |
| **总计** | **162** | 字段名是接口的一部分；使用 `model.parameter_names` 查询顺序 |

读取 CSV 按名字对齐字段。已有九视图网络的预测 CSV 只含 152 个数值字段，读取时补齐默认 Parent。平移采用上游 CSV 数值约定，PyBezierPPM 在写入 Blender 局部位置通道时乘 1000；它不等于网格在世界坐标中的毫米位移。四元数用 WXYZ，四个分量不是四个独立旋转自由度。用优化器拟合时，应考虑位置、旋转、缩放各自的尺度，旋转更新可用单位四元数的局部三维扰动。

蒙皮使用列向量意义下的变换顺序：当前骨骼姿态 × 当前分段关节 × 静止分段关节的逆 × 静止骨矩阵的逆。程序在骨架坐标层混合各骨骼的影响后，施加骨架到 Blender 世界的变换。B-Bone 分段索引按形状键作用后的顶点重新计算。滑块按 Blender 上下限裁剪，越界时对应梯度为零。分段切换和滑块边界处可能只有单侧导数。求解要求非奇异姿态：父级和区域缩放均非零，Stretch To 的目标与起点不能重合，方向与参考轴不能使框架退化。

## 开发入口

| 文件 | 职责 |
|---|---|
| `src/bezierppm_torch/export.py` | 从已安装的官方资产导出静止网格、权重、骨骼与约束配置，记录资源版本和哈希 |
| `src/bezierppm_torch/parameters.py` | 将上游 CSV 的具名字段映射到模型输入 |
| `src/bezierppm_torch/rig.py` | 对端点、缩放及父级变换求值，生成各骨骼的关节矩阵 |
| `src/bezierppm_torch/model.py` | 组合形状键、分段索引、蒙皮和世界坐标变换 |
| `validation/` | 用独立 Blender 前向和数值差分验证 Torch 实现 |

修改骨骼公式后，先比对各关节矩阵，再看同索引顶点误差，最后检查梯度；最近邻误差可能掩盖顶点顺序或局部坐标错误。包内的模型几何精度检验只比较相同参数下的两种实现。参数预测、扫描配准、真实耳形拟合和 HRTF 验证是独立的研究步骤。

## 验证与现成资产

仓库研究环境已完成 PyBezierPPM 几何对照、全参数数值梯度比较，以及离线 wheel 的 CSV、批量梯度和 OBJ 往返测试。CPU 全图 AOTAutograd 捕获（`backend="aot_eager"`）和 P100 float64 前后向也已运行。具体样本、尺度、误差、计时及差分局限见[独立验证报告](validation/README.md)。仅需重做已安装包的 API 验收时：

```bash
python validation/public_api.py neutral.npz Prediction_Parameters_Left.csv
# 额外核对 CUDA 及 CPU 全图自动微分
python validation/public_api.py neutral.npz Prediction_Parameters_Left.csv --cuda --compile
```

本项目共享盘的已验证资源位于 `pinna-research/outputs/BezierPPM-torch-v1/neutral.npz`（相对于 GPU-workspace）。SHA256 为 `514d840192e1a137d363b824370406baa717f62eca6736ac5ab5b036698d864a`。对应的输入 `PPM.blend` SHA256 为 `288e5862a2e060b2422d4d8dbf6587a36cdff50490f6dd39f64cdb773267abb3`。

## 资源来源

BezierPPM 模型资源遵循上游 EUPL-1.2，许可证副本见 `LICENSE.upstream-BezierPPM`。源码仓库不包含导出的模型权重、扫描数据或 Blender 二进制。骨架求值以 Blender v4.3.0 和本项目的独立 Blender 对照为参考。[BezierPPM 上游](https://github.com/Any2HRTF/PPM) · [Blender 骨架求值](https://github.com/blender/blender/blob/v4.3.0/source/blender/blenkernel/intern/armature.cc) · [Blender 约束求值](https://github.com/blender/blender/blob/v4.3.0/source/blender/blenkernel/intern/constraint.cc)
