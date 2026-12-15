# ith3d — 3D 体素级肿瘤异质性量化

[![tests](https://img.shields.io/badge/tests-49%20passed-brightgreen)](#测试)
[![python](https://img.shields.io/badge/python-%3E%3D3.9-blue)](#安装)
[![license](https://img.shields.io/badge/license-MIT-green)](LICENSE)

把 [ITHscore](https://github.com/LiJiaqi96/ITHscore) 的 2D 肿瘤异质性（intra-tumor
heterogeneity, ITH）评估扩展到**全瘤三维体素级**分析，并把原本的研究脚本重构为可复用的
Python 包。

> 2D 方法只在肿瘤最大层面上计算，丢失了沿 z 轴的空间结构。本项目对瘤内**每个体素**建立
> 邻域窗口、提取影像组学特征、聚类成亚区（habitat），再由三维连通域统计得到 ITH 评分。

**已用于已发表研究**：该方法被用于构建基于 3D ITH 生境成像的 MRI 模型，预测肝细胞癌（HCC）
的不同血管模式，成果发表于 *Academic Radiology*（2025）。

> Xie Y, ..., Ding C, Zhang X. *MRI-Based Models Using Habitat Imaging for Predicting
> Distinct Vascular Patterns in Hepatocellular Carcinoma.*
> Acad Radiol. 2025;32(11):6491-6502.
> [doi:10.1016/j.acra.2025.07.010](https://doi.org/10.1016/j.acra.2025.07.010) ·
> [PubMed 40713321](https://pubmed.ncbi.nlm.nih.gov/40713321/)

## 为什么值得看这个仓库

如果你关心的是**如何把一个 O(N_volume) 的逐体素算法变成能跑完的工具**，这里有完整的三个环节：

| 环节 | 做法 | 位置 |
|---|---|---|
| 缩小问题规模 | ROI 包围盒裁剪，把 O(N_volume) 变成 O(N_tumour) | [`ith3d/roi.py`](ith3d/roi.py) |
| 分摊单核负载 | 按体素坐标分片，`ProcessPoolExecutor` 多进程 | [`ith3d/features.py`](ith3d/features.py) |
| 规避 O(N²) 聚类 | 大样本下「采样训练 + 全量预测」 | [`ith3d/clustering.py`](ith3d/clustering.py) |

### 实测加速比

`examples/benchmark_parallel.py`，Apple Silicon 笔记本，5×5×5 邻域，4224 个体素：

| 模式 | 耗时 | 吞吐 | 加速比 |
|---|---:|---:|---:|
| 串行 | 45.95 s | 91.9 vox/s | 1.00× |
| 4 进程 | 20.52 s | 205.8 vox/s | **2.24×** |
| 8 进程 | 18.97 s | 222.7 vox/s | **2.42×** |

8 进程仅比 4 进程快 8%，收益明显递减——原因是每个 worker 启动时要 pickle 一次裁剪后的
体数据，且 pyradiomics 本身单线程但内存占用高。**这类平台特性只有实测才能看出来**，
也是这个仓库想展示的部分。

## 算法流程

```
CT 体数据 + 肿瘤掩膜
      │
      ├─ 1. ROI 包围盒裁剪 (+padding)          roi.py
      │
      ├─ 2. 逐体素邻域特征提取 (一阶统计量 + GLCM)  features.py
      │       └─ 多进程按坐标分片并行
      │
      ├─ 3. 归一化 + K-Means 聚类 → 体素亚区标签    clustering.py
      │       └─ K 可由轮廓系数自动选择
      │
      ├─ 4. 各亚区 18-连通域统计 → ITH 评分        scoring.py
      │
      └─ 5. 标签图写回全瘤空间 (NIfTI)             io.py / roi.py
```

### 关于连通性

评分的核心是「亚区被切成多少块」。本项目用 `scipy.ndimage.generate_binary_structure(3, 2)`，
即**18-连通**（共享面或共享边即相连），是原 2D 代码 `(2, 2)`（8-连通）的直接三维推广。

注意这**不是** 26-连通：26-连通需要 `connectivity=3`。测试里有专门用例锁定这个语义。

## 安装

```bash
git clone https://github.com/scrachel/ith3d.git
cd ith3d
pip install -e ".[test]"
```

`pyradiomics` 在部分 Python 版本上没有预编译 wheel，若安装失败建议用 conda：

```bash
conda create -n ith3d -c conda-forge python=3.10 pyradiomics numpy scipy scikit-learn simpleitk
conda activate ith3d
pip install -e ".[test]"
```

## 快速开始

### 合成 phantom（无需患者数据）

```bash
python examples/quickstart.py
```

```python
from ith3d.phantom import make_sphere_volume
from ith3d.pipeline import compute_ith3d
from ith3d.roi import reconstruct_label_map

image, mask, _ = make_sphere_volume(size=48, n_regions=4, noise=12.0, seed=0)

result = compute_ith3d(image, mask, cluster=4, radius=2, random_state=0)
print(result.ith_score, result.n_clusters)
```

### 真实数据（NIfTI）

```python
from ith3d.io import load_image, load_seg, save_label_map, validate_shapes
from ith3d.pipeline import compute_ith3d
from ith3d.roi import reconstruct_label_map

image = load_image("case.nii.gz")
seg = load_seg("case_seg.nii.gz")
validate_shapes(image, seg)

result = compute_ith3d(
    image, seg,
    cluster=6,
    radius=2,
    workers=8,
    keep_label_map=True,
    random_state=0,
)

# 标签图写回全瘤空间，保留原图 spacing/origin/direction
full = reconstruct_label_map(seg, result.label_map, result.target_point)
save_label_map(full, "case_seg.nii.gz", "case_habitats.nii.gz")
```

### 命令行

```bash
ith3d --image case.nii.gz --seg case_seg.nii.gz --auto-k \
      --workers 8 --out-roi habitats.nii.gz --json
```

## 测试

```bash
pytest -q
```

49 个测试，覆盖：

- **几何与 ROI**：包围盒裁剪、padding 在体积边缘的截断、裁剪-回填往返一致性
- **连通性语义**：面邻接/边邻接/角邻接在 18-连通下的正确判定
- **评分逻辑**：均匀肿瘤得 0、碎裂化使分数上升、分数上下界、非连续标签值
- **特征提取**：**并行结果必须与串行逐位一致**、均匀区域的零方差校验（可捕获轴序错位）
- **端到端**：可复现性、标签图回填不变量、失败路径报错

其中「并行 vs 串行逐位一致」和「均匀区域零方差」是两处真正能抓 bug 的测试：前者保证并行
重构没有打乱体素顺序，后者能发现窗口切片用错轴这类静默错误。

## 项目结构

```
ith3d/
  io.py           # NIfTI / DICOM 读取，标签图写回
  roi.py          # 包围盒裁剪、回填
  features.py     # 逐体素邻域特征提取（并行）
  clustering.py   # K-Means 亚区聚类、K 选择
  scoring.py      # 18-连通域统计与 ITH 评分
  pipeline.py     # 端到端流程、批量处理
  phantom.py      # 合成 phantom（测试用，替代患者数据）
  cli.py          # 命令行入口
tests/            # 49 个测试
examples/         # quickstart + 并行基准
```

## 与原始 2D 实现的差异

本仓库是 [ITHscore](https://github.com/LiJiaqi96/ITHscore)（MIT）的衍生工作。主要改动：

- 新增 `locate_tumor_3d`、`extract_feature_unit` 的第三个空间轴、`calITHscore_3d`
- 连通域结构由 2D `(2,2)` 推广为 3D `(3,2)`（18-连通）
- 邻域掩膜由「整卷同尺寸逐体素重建」改为窗口级掩膜，降低内存分配开销
- 新增亚区标签图回填全瘤空间与几何信息保留
- 大规模体素下的 K-Means 采样训练路径
- 重构为按职责拆分的包，补充类型标注、参数校验与测试

被注释掉的 `gldm/glrlm/glszm/ngtdm` 等特征类已移除：它们对固定立方体邻域无实际意义。

## 声明

本项目仅用于**科研与算法研究**，不构成医疗器械，不可用于临床诊断。

仓库内**不包含任何患者数据**：测试与示例全部使用 `ith3d/phantom.py` 生成的合成
phantom。`.gitignore` 已排除 `*.nii*`、`*.dcm` 等影像格式以防误提交。

## 引用

### 本项目方法的实际应用

本 3D ITH 方法已被用于以下研究，可作为方法有效性的参考：

> Xie Y, Zhang T, Liu Z, Yan Z, Yu Y, Qu Q, Gu C, **Ding C**, Zhang X.
> MRI-Based Models Using Habitat Imaging for Predicting Distinct Vascular Patterns in
> Hepatocellular Carcinoma. *Academic Radiology*. 2025 Nov;32(11):6491-6502.
> doi:[10.1016/j.acra.2025.07.010](https://doi.org/10.1016/j.acra.2025.07.010)
> · PMID: [40713321](https://pubmed.ncbi.nlm.nih.gov/40713321/)

### 上游 2D 方法（须同时引用）

若使用本项目，请同时引用原始 ITHscore 方法：

> Li et al., ITHscore: comprehensive quantification of intra-tumor heterogeneity in NSCLC
> by multi-scale radiomic features, *European Radiology*, 2022.

## 许可

MIT，见 [LICENSE](LICENSE)。本项目的上游来源与第三方版权声明见 [NOTICE](NOTICE)。
