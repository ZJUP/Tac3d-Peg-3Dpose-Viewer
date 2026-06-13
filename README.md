# Tac3d-Peg-3Dpose-Viewer

这是一个基于 Tac3D 触觉传感器的 peg/cylinder 3D 姿态估计与 Rerun 实时可视化项目。

项目使用两个 Tac3D 指尖触觉传感器，实时接收触觉点云、形变和力数据，估计被夹持 peg/cylinder 的 3D 轴线姿态，并在 Rerun 中显示点云、接触区域、单侧接触线和融合后的 peg 轴线。

当前估计的是圆柱类物体的轴线姿态：

- 轴线中心点 `center`
- 轴线方向 `direction`
- 便于观察的 yaw / pitch 角度
<img width="1920" height="1080" alt="7f328a6fc3942f860cf8aeaa91e20b91" src="https://github.com/user-attachments/assets/abcb66cf-2b16-4019-bd13-881f5629e1a4" />

注意：对理想圆柱或 peg 来说，仅靠接触线几何通常不能直接观测“绕自身轴线的旋转角”。所以这里的 3Dpose 更准确地说是 peg/cylinder 的 3D axis pose，而不是完整 6-DoF pose。

## 硬件和运行前提

需要：

- 两个 Tac3D 触觉传感器
  <img width="1280" height="1707" alt="eb9f934c2d5f1bcdbb66db57f93bbc36" src="https://github.com/user-attachments/assets/27ab049e-301f-477c-8f34-073758abc29f" />

- Tac3D-Core 或 Tac3D-Desktop 正在运行
  <img width="1911" height="1086" alt="71f1efd725f2f84ca660d4d442416553" src="https://github.com/user-attachments/assets/279b992a-f123-4dd2-a27e-53182d906372" />

- Tac3D SDK 的 Python API：`PyTac3D.py`
- Python 3.10+
- Rerun Viewer

Tac3D Python API 是 UDP 接收端。它本身不产生数据，需要 Tac3D-Core 或 Tac3D-Desktop 先把传感器数据通过 UDP 发到本机。默认端口是 `9988`。

## 安装

```powershell
cd Tac3d-Peg-3Dpose-Viewer
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -e .
```

`PyTac3D.py` 通常来自 Tac3D SDK，不在 `requirements.txt` 里。运行时用下面任意一种方式指定它。

方式一：命令行参数：

```powershell
tac3d-peg-3dpose-viewer --sdk-pytac3d-dir "C:\path\to\Tac3D-API\python\PyTac3D"
```

方式二：环境变量：

```powershell
$env:PYTAC3D_DIR = "C:\path\to\Tac3D-API\python\PyTac3D"
tac3d-peg-3dpose-viewer
```

方式三：把 SDK 放到下面任一相对路径：

```text
vendor/Tac3D-SDK/Tac3D-API/python/PyTac3D
Tac3D-SDK/Tac3D-API/python/PyTac3D
```

## 运行

安装成命令行工具后运行：

```powershell
tac3d-peg-3dpose-viewer `
  --sdk-pytac3d-dir "C:\path\to\Tac3D-API\python\PyTac3D" `
  --left-sn DM1-GWM0066 `
  --right-sn DM1-GWM0058 `
  --port 9988
```

也可以直接从源码运行：

```powershell
$env:PYTHONPATH = ".\src"
python -m tac3d_peg_3dpose_viewer.viewer --sdk-pytac3d-dir "C:\path\to\PyTac3D"
```

## 示例文件夹有什么用

`examples/` 文件夹用来放“如何运行这个项目”的示例脚本。它不是核心算法代码，也不是必须导入的 Python 包。

当前示例：

```text
examples/run_viewer.ps1
```

这个 PowerShell 脚本把常用参数写好，方便 Windows 下快速启动 viewer。你只需要传入 Tac3D SDK 里的 `PyTac3D` 文件夹路径：

```powershell
.\examples\run_viewer.ps1 -PyTac3DDir "C:\path\to\Tac3D-API\python\PyTac3D"
```

以后如果有不同硬件摆放、不同传感器序列号、不同实验参数，可以继续在 `examples/` 里放更多脚本，例如：

- `run_native_layout.ps1`
- `run_no_ema.ps1`
- `run_percentile_selection.ps1`

这样做的好处是：核心代码保持干净，常用运行方式也可以被清楚保存下来。

## 核心方法最小简介

这个项目的核心方法可以简化成一句话：

先从 Tac3D 点云里找出“有接触意义”的区域，再用 PCA 找出这片接触区域的主方向，最后把左右两个指尖的主方向融合成 peg/cylinder 的 3D 轴线方向。

PCA 可以理解为“找一堆点(点云)的最主要的延展方向, 即投影后在哪个方向的方法最大, 哪个方向就是主方向”。如果接触区域像一条细长的线，那么这些点在某个方向上分布最长。PCA 会把这个最长方向找出来，这个方向就可以近似看成圆柱和指尖表面的接触线方向。

在单个指尖上：

1. 读取 Tac3D 的表面点云 `3D_Positions`
2. 用形变量或力计算每个点的接触强度 `score`
3. 用死区阈值去掉噪声点
4. 对剩余点做加权 PCA
5. 最大特征值对应的特征向量就是该指尖估计出的接触线方向

对两个指尖：

1. 左右指尖分别得到一条接触线
2. 因为 PCA 方向没有正负，所以先把左右方向符号对齐
3. 对左右方向取平均并归一化，得到融合后的 peg/cylinder 轴线方向
4. 对左右接触中心取中点，作为当前轴线中心的近似

## 方法细节

### 1. 接收 Tac3D 数据帧

程序创建 `PyTac3D.Sensor(...)`，监听 UDP 数据。每个完整帧到达后，SDK 调用回调函数。

回调只做轻量工作：读取帧字段并放入队列，主循环再处理最新帧。这样可以避免在 SDK 接收线程里做重计算导致丢帧。

使用的主要字段：

- `SN`：传感器序列号
- `index`：帧编号
- `3D_Positions`：指尖表面 3D 点云
- `3D_Displacements`：每个点的形变量
- `3D_Forces`：每个点的局部分布力
- `3D_ResultantForce`：合力
- `3D_ResultantMoment`：合力矩

### 2. 计算接触强度

每个点先得到一个接触强度 `score`。

默认：

```text
--contact-mode auto
```

`auto` 会优先使用形变量：

```python
score_i = norm(displacement_i)
```

如果没有形变量数据，再使用局部分布力：

```python
score_i = norm(force_i)
```

也可以手动指定：

```powershell
--contact-mode displacement
--contact-mode force
```

### 3. 接触点加权

默认方法是加权 PCA：

```text
--contact-selection weighted
--deformed-min-score 0.05
--weight-power 2.0
```

保留死区阈值 `deadzone`，但不再把所有点硬切成等权的“参与/不参与”。每个点的权重是连续变化的：

```python
weight_i = max(score_i - deadzone, 0) ** weight_power
```

含义：

- `score_i <= deadzone`：权重为 0，视为噪声或无效形变
- `score_i` 刚超过死区：权重很小，只产生弱影响
- `score_i` 明显超过死区：权重大，对 PCA 影响更明显

这样做是为了避免硬阈值或固定百分比选点带来的跳变。当两个 score 接近但空间位置相距较远的点在阈值附近来回切换时，二值 mask 会让 PCA 输入点集突然变化；加权法让影响连续变化，从而减少估计噪声。

保留两种对比方法：

```powershell
--contact-selection threshold
--contact-selection percentile --contact-percentile 85
```

### 4. 单侧加权 PCA

对每个指尖分别估计接触线。

加权中心：

```python
center = sum(weight_i * point_i) / sum(weight_i)
```

加权协方差：

```python
centered_i = point_i - center
cov = sum(weight_i * centered_i * centered_i.T) / sum(weight_i)
```

对 `cov` 做特征值分解，最大特征值对应的特征向量就是接触区域的主延展方向：

```python
direction = eigenvector_of_largest_eigenvalue(cov)
```

这个方向被解释为 peg/cylinder 在该指尖表面上的接触线方向。

### 5. 统一显示坐标系

两个 Tac3D 传感器各自有局部坐标系。程序把左右两侧的点云、接触中心和方向转换到统一的 Rerun 显示坐标系中：

- `world X+`：屏幕右方
- `world Y+`：屏幕内侧
- `world Z+`：屏幕上方

如果右侧传感器安装方向和默认假设相反，可以用：

```powershell
--right-flip-x
--right-flip-y
--right-flip-z
```

调试原始坐标系时可以用：

```powershell
--layout native
```

### 6. 左右接触线融合

左右两侧都检测到有效接触后，程序融合两条接触线：

1. 先把右侧方向和左侧方向符号对齐。PCA 方向本身没有正负，`[1, 0, 0]` 和 `[-1, 0, 0]` 表示同一条线。
2. 对左右方向取平均并归一化，得到 peg 轴线方向估计。
3. 对左右接触中心取中点，作为当前 peg 轴线中心的近似。

当前融合仍是轻量几何方法，没有把已知直径作为硬约束做完整圆柱优化。

### 7. 时序滤波

默认对融合后的 peg 轴线中心和方向做 EMA：

```text
--axis-filter ema
--ema-alpha 0.5
```

EMA 公式：

```python
filtered = alpha * current + (1 - alpha) * previous
```

`alpha` 越小越平滑，但延迟越大；`alpha` 越大越跟手，但抖动更明显。

关闭时序滤波：

```powershell
--axis-filter none
```

### 8. Rerun 实时显示

Rerun 中显示：

- surface point cloud：Tac3D 表面点云
- red points：当前认为有接触意义的候选点
- green lines：每个指尖单独估计出的接触线
- blue line：融合后的 peg/cylinder 轴线
- gray line：EMA 开启时的原始融合轴线
- metrics：yaw、pitch、confidence、contact count、force norm、queue dropped 等

## 重要参数

| 参数 | 默认值 | 含义 |
| --- | --- | --- |
| `--port` | `9988` | Tac3D UDP 接收端口 |
| `--left-sn` | `DM1-GWM0066` | 左侧传感器序列号 |
| `--right-sn` | `DM1-GWM0058` | 右侧传感器序列号 |
| `--contact-mode` | `auto` | 优先用形变量，没有形变量再用力 |
| `--contact-selection` | `weighted` | 使用加权 PCA 处理接触点 |
| `--deformed-min-score` | `0.05` | 形变/力 score 的死区阈值 |
| `--weight-power` | `2.0` | 加权 PCA 的权重指数 |
| `--axis-filter` | `ema` | 融合轴线的时序滤波 |
| `--ema-alpha` | `0.5` | EMA 平滑系数 |
| `--layout` | `facing` | 模拟夹爪左右相对显示 |

## 当前限制

- 当前显示的是 axis pose。peg 绕自身圆形轴线的 roll 角没有直接估计。
- 当前中心点估计是左右接触中心的中点，不是完整约束圆柱拟合。
- 已知轴直径目前只作为参考值记录，没有作为硬几何约束参与优化。
- 传感器安装标定仍然重要。可以用 `--right-flip-*`、`--swap` 和 `--layout native` 检查安装方向假设。

## 许可证

MIT License.
