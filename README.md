# CEE TPC GNN 寻迹

正式训练与推理使用 C++ + LibTorch，在 NVIDIA GPU 上运行。每个 `(event_id, sector)` 单独建图。输入为重建后的三维 hit，输出为每个 hit 的候选径迹编号。

- `data_preprocessing.py` 从 ROOT 的 `CeeTpcHit` 分支导出 hit。
- `train.cc` 是训练入口，`evaluate_events.cc` 是推理入口。
- `src/MetricLearning.cc` 训练 hit 嵌入并选择建图参数。`src/PreProcessing.cc` 在嵌入空间构图，`src/EdgeClassificationGNN.cc` 用两轮消息传递给边打分。
- `src/Training.cc` 负责训练和边级评估，`src/PostProcessing.cc` 用连通分量组装候选径迹。
- `include/cee_tpc/TrackFinder.hh` 提供 CeeRoot 接口，`src/TrackFinder.cc` 加载权重并串联推理步骤。
- 两个命令共用 `src/EventIO.cc` 的 CSV 读写。
- `analysis/` 包含径迹评估、阈值扫描和作图、分裂与边分数诊断。从项目根目录用 `python3 -m analysis.<模块名>` 运行。

## 运行环境

| 用途 | 所需环境 |
| --- | --- |
| GPU 编译、训练和推理 | NVIDIA GPU、兼容驱动、含 `nvcc` 的 CUDA Toolkit、CUDA 版 LibTorch、支持 C++20 的编译器和 CMake 3.18 或更高版本。CUDA Toolkit 版本应与所用 LibTorch 的要求匹配。 |
| 从 ROOT 导出 hit | Python 3 和能在该解释器中导入的 ROOT / PyROOT。导出可在 Mac 完成，再把 CSV 上传到服务器。 |
| 评估或诊断已有 CSV | Python 3 和 `pandas`。阈值扫描、边分数诊断还会调用已构建的 `evaluate_events`。 |
| 绘制阈值曲线 | Python 3、`pandas` 和 `matplotlib`。本地用 Python 3.14 验证过。 |
| 执行合成数据冒烟测试 | Python 3 标准库，以及已构建的 `train` 和 `evaluate_events`。 |

安装评估和绘图依赖，并按需检查 PyROOT 或 PyTorch 环境：

```bash
python3 -m pip install pandas matplotlib
python3 -c 'import ROOT; print(ROOT.gROOT.GetVersion())'
python3 -c 'import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())'
```

只做 CSV 评估时安装 `pandas` 即可。使用 PyTorch 自带的 LibTorch 时，可用 `python3 -c 'import torch; print(torch.utils.cmake_prefix_path)'` 查询 `CMAKE_PREFIX_PATH`。

## 在 NVIDIA 服务器运行

在本目录运行。导出使用能导入 PyROOT 的 Python。编译使用 C++20 编译器、CMake 和服务器上 CUDA 版 LibTorch，设置 `CMAKE_PREFIX_PATH` 指向 LibTorch 的安装目录。

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH=/path/to/libtorch
cmake --build build --parallel
mkdir -p data/raw outputs
python3 data_preprocessing.py data/train_hits.csv data/raw/jam_uu_reco.root --truth
python3 data_preprocessing.py data/new_hits.csv /path/to/new_events.root
./build/train data/train_hits.csv outputs/cee_model.pt
./build/evaluate_events data/new_hits.csv outputs/cee_model.pt outputs/reco_tracks.csv
```

- 导出支持多个 ROOT 文件。事件编号在一次导出中连续分配，`source_file` 和 `source_entry` 可回查原事件。用 `--max-events 1` 可先检查一场事件。
- `train` 在模型路径后依次接收搜索半径上限、每个 hit 的出边数上限和两个模型各自的训练轮数，默认 `1.0`、`16`、`20`。半径以嵌入空间为单位。
- 按事例做 80% / 10% / 10% 划分。嵌入 MLP 输入 `x, y, z, pad row`，在训练集上拉近同一真径迹的相邻 hit，推开不同真径迹的近邻。候选边指向同一 sector 中更高的 pad row，嵌入距离决定是否连边。
- 验证集比较半径和邻居数上限各取一半或原值的四种组合，选择达到最大真边覆盖数 99% 且候选边最少的可用组合。随后训练 GNN，并按验证集边 F1 选择组轨阈值。边分类中，相同 MC 编号的已知边为正例，空白或负真值从损失中排除。
- checkpoint 包含嵌入、GNN 权重、归一化参数、邻居参数和组轨阈值。由几何构图训练的 checkpoint 需重新训练。GPU 邻居搜索使用 LibTorch 分批计算精确距离，峰值和耗时应在目标占有率下实测。
- 推理输出 `event_id,sector,hit_id,reco_track_id`。径迹编号在每个 sector 内分配，孤立 hit 的编号为 `-1`。

度量学习构图参考 [Exa.TrkX §3.2、§5.2](https://link.springer.com/article/10.1140/epjc/s10052-021-09675-8)。

## 记录推理耗时

```bash
./build/evaluate_events data/new_hits.csv outputs/cee_model.pt outputs/reco_tracks.csv \
  --timings outputs/timings.csv
```

计时 CSV 每个事件一行，记录 `event_id`、`n_hits` 和以下耗时，单位为毫秒。`--timings` 可以和边阈值一起使用。

| 字段 | 计时范围 |
| --- | --- |
| `total_ms` | 单次 `find_tracks()` 从开始到候选径迹组装完成的墙钟时间 |
| `graph_build_ms` | CPU 整理 hit、数据上传和 GPU 建边的墙钟时间，开启计时时会等待当前 CUDA stream 完成建图 |
| `gnn_ms`、`components_ms` | GNN 打分和连通分量计算在各 sector 上的耗时之和，CUDA 构建使用 CUDA events，CPU 测试构建使用墙钟 |
| `result_copy_wait_ms` | 连通分量结果回传到 CPU 的等待时间，可能包含仍在执行的 GPU 工作，CPU 测试构建中为 0 |
| `track_assembly_ms` | CPU 组装候选径迹的墙钟时间 |

各阶段读数可能重叠，整事件延迟以 `total_ms` 为准。开启计时时，命令行还会汇报模型加载、输入 CSV 读取和预测 CSV 写出的总耗时。C++ 调用方可传入 `cee_tpc::TrackFindingTimings timings`，通过 `finder.find_tracks(event_hits, timings)` 取得同样的逐事件字段。

## 径迹级测试基线

使用带 `mc_track_id` 的 hit CSV。以下命令把当前训练实际使用的事件划分和 checkpoint 保存在同一目录。评估脚本使用 pandas。

```bash
mkdir -p outputs/baseline
./build/train data/train_hits.csv outputs/baseline/model.pt 1.0 16 20 outputs/baseline/event_split.csv
./build/evaluate_events data/train_hits.csv outputs/baseline/model.pt outputs/baseline/tracks.csv
python3 -m analysis.evaluate_tracks data/train_hits.csv outputs/baseline/tracks.csv \
  --split-file outputs/baseline/event_split.csv --split test
```

`evaluate_events` 只使用重建 hit 信息。评估按清单筛选测试事件，并校验输入与预测的 hit ID。径迹按 `(event_id, sector)` 匹配，真值和重建片段各需至少 5 个 hit，共有 hit 比例在双方都要超过 50%。`--split validation` 可评估验证集。评估整批外部样本时使用 `--all-events`。

## 在验证集上比较组轨阈值

复用正式训练的模型和事件划分。脚本默认在验证集比较 `0.60` 到 `0.95`，间隔 `0.05`。`--thresholds` 可指定候选值。

```bash
python3 -m analysis.scan_thresholds data/train_hits.csv outputs/baseline/model.pt \
  outputs/baseline/event_split.csv outputs/baseline/validation_thresholds.csv
python3 -m analysis.plot_threshold_selection outputs/baseline/validation_thresholds.csv \
  outputs/baseline/threshold_efficiency_purity
```

根据验证集的效率、误合并率和分裂率选定阈值。确认测试结果时，把选定阈值作为 `evaluate_events` 的第四个参数，输出到新的跟踪 CSV，再用 `--split test` 评估。

## 分析新增的径迹分裂

使用两份覆盖验证事件的预测 CSV，按真径迹 hit 数、最大 pad row 缺口和 sector hit 数统计新增分裂。输出 CSV 还记录每条新增分裂真径迹在两份预测里的匹配状态。

```bash
python3 -m analysis.diagnose_splits data/train_hits.csv outputs/baseline/tracks.csv \
  outputs/baseline/tracks_threshold_090.csv outputs/baseline/event_split.csv \
  outputs/baseline/new_splits_090.csv
```

对从匹配变成漏配的径迹，可以用同一 checkpoint 审查跨碎片真边。输入保留所选事件的完整 hit，评分使用正常推理的同一套建图和 GNN。`best_direct` 是直接连接两个达到分裂统计门槛的碎片的最高真边分数。`best_crossing` 也包括连接到较小碎片或未分配 hit 的边。

```bash
python3 -m analysis.audit_split_edges data/train_hits.csv outputs/baseline/tracks_threshold_090.csv \
  outputs/baseline/new_splits_090.csv outputs/baseline/model.pt \
  outputs/baseline/true_bridge_scores_090.csv
```

## 嵌入 CeeRoot

CeeRoot 的 CMake 工程可以通过 `add_subdirectory` 引入本目录，并链接 `cee_tpc_gnn`。初始化时创建一个 `TrackFinder`，然后逐事件传入由 `CeeTpcHit` 转换得到的坐标、事件内 hit ID、sector 和 pad row。

```cpp
#include "cee_tpc/TrackFinder.hh"

cee_tpc::TrackFinder finder("outputs/cee_model.pt");
// event_hits 是当前事件的 std::vector<cee_tpc::Hit>
const auto tracks = finder.find_tracks(event_hits);
```

`python3 smoke_test.py ./build` 用合成数据检查训练、事件划分导出、权重保存和无真值推理。Mac 本地可以在临时构建目录加 `-DCEE_TPC_CPU_TEST=ON` 编译测试版。服务器正式构建用默认配置，CUDA 不可用时程序会报错。
