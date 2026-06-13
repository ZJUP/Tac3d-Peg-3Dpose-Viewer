#!/usr/bin/env python3
"""
同时接收两个 Tac3D 指尖传感器的数据，并实时估计被夹持 peg/cylinder 的 3D 姿态。

这个脚本和 SO101、Elite、LeRobot 都没有强绑定关系。你可以把它理解成一个
“Tac3D 双指尖 peg pose 估计和 Rerun 可视化工具”。

运行前需要先让 Tac3D-Core 或 Tac3D-Desktop 把两个指尖的数据通过 UDP 发到
本机。Tac3D SDK 默认使用的 UDP 端口通常是 9988。

默认传感器摆放:
    左侧指尖:  DM1-GWM0066
    右侧指尖:  DM1-GWM0058

常用运行方式:
    python -m tac3d_peg_3dpose_viewer.viewer

开启 EMA 平滑，alpha 越小越稳但延迟越明显:
    python -m tac3d_peg_3dpose_viewer.viewer --ema-alpha 0.5

关闭 EMA 平滑，直接看原始融合轴:
    python -m tac3d_peg_3dpose_viewer.viewer --axis-filter none

如果只想看传感器原始坐标系，而不是夹爪左右相对的显示方式:
    python -m tac3d_peg_3dpose_viewer.viewer --layout native

默认用加权 PCA，也就是死区以上的点都会参与，但影响大小由 score 连续决定:
    python -m tac3d_peg_3dpose_viewer.viewer --deformed-min-score 0.05 --weight-power 2.0

如果要回到硬阈值选点方法:
    python -m tac3d_peg_3dpose_viewer.viewer --contact-selection threshold --deformed-min-score 0.05

如果要回到原来的最高百分位选点方法:
    python -m tac3d_peg_3dpose_viewer.viewer --contact-selection percentile --contact-percentile 90

如果要修改已知圆轴直径参考值:
    python -m tac3d_peg_3dpose_viewer.viewer --shaft-diameter-mm 8.8
"""

from __future__ import annotations

import argparse
import importlib
import os
import queue
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import rerun as rr


# 这里写的是两个 Tac3D 指尖传感器的序列号。
# 默认把 0066 放到画面左侧，把 0058 放到画面右侧。
LEFT_SN = "DM1-GWM0066"
RIGHT_SN = "DM1-GWM0058"

# 你当前夹取的圆轴直径约为 8.8 mm。
# 注意：当前算法还没有把这个值作为硬约束去反推姿态，只是作为 Rerun 里的参考信息。
SHAFT_DIAMETER_MM = 8.8

PYTAC3D_DIR_ENV = "PYTAC3D_DIR"

# PyTac3D.py is distributed with the Tac3D SDK rather than as a normal PyPI dependency.
# Users can either pass --sdk-pytac3d-dir, set PYTAC3D_DIR, or place the SDK in one of
# these common repository-relative locations.
SDK_PYTAC3D_RELATIVE_CANDIDATES = (
    Path("vendor") / "Tac3D-SDK" / "Tac3D-API" / "python" / "PyTac3D",
    Path("Tac3D-SDK") / "Tac3D-API" / "python" / "PyTac3D",
)


@dataclass
class Tac3DFrame:
    """保存 Tac3D SDK 每次回调送来的一帧数据。"""

    # sn 是传感器序列号，用来区分这帧数据来自左指尖还是右指尖。
    sn: str

    # index 是 Tac3D 自己给每帧数据的编号。
    index: int

    # send_timestamp / recv_timestamp 是 Tac3D 数据包里的时间戳。
    # wall_time 是本 Python 程序收到数据时的本机时间。
    send_timestamp: float | None
    recv_timestamp: float | None

    # positions 是指尖表面的 3D 点云坐标。
    # displacements 是相对无接触状态的形变量。
    # forces 是每个点估计出的局部分布力。
    # normals 是表面法向。
    positions: np.ndarray | None
    displacements: np.ndarray | None
    forces: np.ndarray | None
    normals: np.ndarray | None

    # resultant_force / resultant_moment 是 Tac3D SDK 给出的合力和合力矩，wall_time 是电脑本机收到这帧 Tac3D 数据时的真实时间。
    resultant_force: np.ndarray | None
    resultant_moment: np.ndarray | None
    wall_time: float


@dataclass
class ContactEstimate:
    """保存单个指尖上接触区域和接触线的估计结果。"""

    # has_contact 表示当前是否认为这个指尖发生了有效接触。
    has_contact: bool

    # center 是接触区域的中心点。
    # direction 是通过 PCA 拟合出的接触线方向。
    center: np.ndarray
    direction: np.ndarray

    # contact_points 是被选中的接触点集合。
    # mask 是布尔数组，长度等于点云点数，True 表示该点被认为属于接触区域。
    contact_points: np.ndarray
    mask: np.ndarray

    # score 是每个点的接触强度。
    # 当前可以用形变量大小或者局部分布力大小作为 score。
    score: np.ndarray
    score_name: str
    score_max: float

    # line_width 是接触区域在接触线垂直方向上的宽度近似值。
    # confidence 越接近 1，说明接触点越像一条细长线，PCA 拟合出的方向越可信。
    line_width: float
    contact_count: int
    confidence: float

    # force_norm / moment_norm 是合力和合力矩的模长，方便在 Rerun 里观察。
    force_norm: float
    moment_norm: float


@dataclass
class AxisEmaState:
    """State for smoothing the fused shaft axis across frames."""

    center: np.ndarray | None = None
    direction: np.ndarray | None = None


class LatestFrameStore:
    """在 Tac3D 回调线程和主循环之间传递最新数据。

    Tac3D SDK 收到 UDP 数据后会调用 callback。callback 里不能做太重的计算，
    否则容易堵住数据接收。因此这里先把数据帧放进队列，主循环再取出来处理。
    """

    def __init__(self, sensor_sns: set[str], max_queue_size: int) -> None:
        self.sensor_sns = sensor_sns
        self.samples: queue.Queue[Tac3DFrame] = queue.Queue(maxsize=max_queue_size)
        self.callback_errors = 0
        self.queue_dropped = 0

    def callback(self, frame: dict[str, Any], param: Any) -> None:
        """Tac3D SDK 每收到一帧数据就会调用这个函数。"""

        # param 是 PyTac3D 回调接口预留的参数，这里没有使用。
        del param
        try:
            sn = str(frame.get("SN", ""))

            # 只处理我们关心的两个指尖，其他传感器的数据直接忽略。
            if sn not in self.sensor_sns:
                return

            # Tac3D SDK 给的是字典。这里把需要的字段拷贝出来，整理成 Tac3DFrame。
            sample = Tac3DFrame(
                sn=sn,
                index=int(frame.get("index", -1)),
                send_timestamp=_float_or_none(frame.get("sendTimestamp")),
                recv_timestamp=_float_or_none(frame.get("recvTimestamp")),
                positions=_copy_array(frame.get("3D_Positions")),
                displacements=_copy_array(frame.get("3D_Displacements")),
                forces=_copy_array(frame.get("3D_Forces")),
                normals=_copy_array(frame.get("3D_Normals")),
                resultant_force=_copy_array(frame.get("3D_ResultantForce")),
                resultant_moment=_copy_array(frame.get("3D_ResultantMoment")),
                wall_time=time.time(),
            )

            try:
                # put_nowait 表示“队列没满就放进去，满了就立刻报错”。
                # 这样可以避免回调线程被阻塞。
                self.samples.put_nowait(sample)
            except queue.Full:
                # 如果主循环处理太慢，队列可能满。这里记录丢帧次数，后面显示到 Rerun。
                self.queue_dropped += 1
        except Exception:
            # 回调函数里不能让异常直接抛出去，否则可能影响 SDK 的接收线程。
            self.callback_errors += 1

    def drain_latest(self, latest: dict[str, Tac3DFrame]) -> int:
        """把队列里积累的数据全部取出来，只保留每个传感器的最新一帧。"""

        count = 0
        while True:
            try:
                sample = self.samples.get_nowait()
            except queue.Empty:
                return count
            latest[sample.sn] = sample
            count += 1


def parse_args() -> argparse.Namespace:
    """解析命令行参数。

    argparse 的作用是把终端里的参数转换成 Python 对象。例如:
        --fps 30
    最后会变成:
        args.fps == 30

    这样你后续改参数时，不需要每次都改源码。
    """

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=9988, help="Tac3D SDK 的 UDP 接收端口。")
    parser.add_argument("--left-sn", default=LEFT_SN, help="画面左侧指尖的传感器序列号。")
    parser.add_argument("--right-sn", default=RIGHT_SN, help="画面右侧指尖的传感器序列号。")
    parser.add_argument("--swap", action="store_true", help="交换左右两个传感器的显示角色。")
    parser.add_argument(
        "--sdk-pytac3d-dir",
        type=Path,
        default=None,
        help="包含 PyTac3D.py 的文件夹。默认会在工程目录里自动寻找。",
    )
    parser.add_argument("--fps", type=float, default=30.0, help="Rerun 可视化刷新频率。")
    parser.add_argument("--duration", type=float, default=0.0, help="运行秒数。0 表示一直运行，直到按 Ctrl+C。")
    parser.add_argument(
        "--separation",
        type=float,
        default=80.0,
        help="只用于显示的左右指尖间距，不代表真实夹爪标定距离。",
    )
    parser.add_argument(
        "--layout",
        choices=["facing", "native"],
        default="facing",
        help=(
            "'facing' 表示把两个 Tac3D 表面显示成夹爪里相对的左右指尖。"
            "'native' 表示保留传感器原始坐标系的并排显示。"
        ),
    )
    parser.add_argument(
        "--right-flip-x",
        action="store_true",
        help="如果右侧传感器安装方向相反，就把右侧传感器局部 x 轴取反。",
    )
    parser.add_argument(
        "--right-flip-y",
        action="store_true",
        help="如果右侧传感器安装方向相反，就把右侧传感器局部 y 轴取反。",
    )
    parser.add_argument(
        "--right-flip-z",
        action="store_true",
        help="如果右侧传感器安装方向相反，就把右侧传感器局部 z 轴取反。",
    )
    parser.add_argument(
        "--contact-mode",
        choices=["auto", "displacement", "force"],
        default="auto",
        help="用什么信号判断接触点。auto 会优先用形变量，没有形变量再用力。",
    )
    parser.add_argument(
        "--contact-selection",
        choices=["weighted", "threshold", "percentile"],
        default="weighted",
        help="接触点选择方法。weighted 用连续权重做 PCA；threshold 选择所有超过阈值的点；percentile 选择 score 最高的一批点。",
    )
    parser.add_argument(
        "--deformed-min-score",
        type=float,
        default=0.05,
        help="weighted/threshold 模式下的死区阈值。score 不超过这个值的点不参与 PCA。",
    )
    parser.add_argument(
        "--weight-power",
        type=float,
        default=2.0,
        help="weighted 模式下的权重指数。权重为 max(score - deadzone, 0) ** weight_power。",
    )
    parser.add_argument(
        "--contact-percentile",
        type=float,
        default=85.0,
        help="percentile 选点模式下的接触强度百分位阈值。默认 85 表示取接触强度最高的 15%% 点。",
    )
    parser.add_argument(
        "--min-score",
        type=float,
        default=0.02,
        help="percentile 选点模式下认为发生接触所需的最小最大接触强度。",
    )
    parser.add_argument(
        "--min-contact-points",
        type=int,
        default=8,
        help="PCA 拟合接触线所需的最少接触点数量。",
    )
    parser.add_argument(
        "--force-scale",
        type=float,
        default=20.0,
        help="Rerun 中合力箭头的显示缩放倍率，只影响可视化长度。",
    )
    parser.add_argument(
        "--axis-length",
        type=float,
        default=80.0,
        help="Rerun 中拟合出的接触线和圆轴线的显示长度。",
    )
    parser.add_argument(
        "--ema-alpha",
        type=float,
        default=0.5,
        help="圆轴方向和中心点的 EMA 平滑系数。1 完全跟随当前帧，默认 0.5。",
    )
    parser.add_argument(
        "--axis-filter",
        choices=["ema", "none"],
        default="ema",
        help="圆轴融合结果的时序滤波方法。默认 ema；none 表示不做时序滤波。",
    )
    parser.add_argument(
        "--shaft-diameter-mm",
        type=float,
        default=SHAFT_DIAMETER_MM,
        help="已知圆轴直径参考值。当前只用于显示和日志，不作为拟合硬约束。",
    )
    parser.add_argument(
        "--spawn-rerun",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="是否自动打开 Rerun Viewer。",
    )
    parser.add_argument(
        "--calibrate-on-start",
        action="store_true",
        help="启动后对两个 Tac3D 发送零点校准命令。只能在无接触状态下使用。",
    )
    return parser.parse_args()


def _float_or_none(value: Any) -> float | None:
    """把输入值尽量转成 float，失败时返回 None。"""

    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _copy_array(value: Any) -> np.ndarray | None:
    """把 SDK 返回的数据复制成 numpy 数组。

    这里主动 copy 一份，是为了避免后续处理时引用到 SDK 内部可能复用的缓存。
    """

    if value is None:
        return None
    try:
        arr = np.asarray(value, dtype=np.float64)
    except Exception:
        return None
    if arr.size == 0:
        return None
    return arr.copy()


def find_default_pytac3d_dir() -> Path | None:
    """自动寻找 PyTac3D.py 所在目录。

    优先使用 PYTAC3D_DIR 环境变量；如果没有设置，再从当前脚本位置和当前工作目录逐层向上找。
    """

    env_dir = os.environ.get(PYTAC3D_DIR_ENV)
    if env_dir:
        candidate = Path(env_dir).expanduser().resolve()
        if (candidate / "PyTac3D.py").is_file():
            return candidate

    script_path = Path(__file__).resolve()
    candidates = []
    for base in (script_path.parent, *script_path.parents, Path.cwd()):
        for relative_path in SDK_PYTAC3D_RELATIVE_CANDIDATES:
            candidates.append(base / relative_path)

    for candidate in candidates:
        if (candidate / "PyTac3D.py").is_file():
            return candidate
    return None


def import_pytac3d(sdk_dir: Path | None) -> Any:
    """导入 PyTac3D 模块。

    如果 PyTac3D 没有安装到当前 Python 环境，就把 SDK 文件夹临时加入 sys.path。
    这样 Python 才能找到 PyTac3D.py。
    """

    candidates: list[Path] = []
    if sdk_dir is not None:
        candidates.append(sdk_dir)

    default_dir = find_default_pytac3d_dir()
    if default_dir is not None:
        candidates.append(default_dir)

    for candidate in candidates:
        if (candidate / "PyTac3D.py").is_file():
            sys.path.insert(0, str(candidate))
            return importlib.import_module("PyTac3D")

    raise SystemExit(
        "找不到 PyTac3D.py。请用 --sdk-pytac3d-dir 指定 PyTac3D 文件夹，"
        f"或设置 {PYTAC3D_DIR_ENV} 环境变量。"
    )


def normalize(v: np.ndarray) -> np.ndarray:
    """把向量归一化成单位向量。

    如果向量长度太接近 0，就返回零向量，避免除以 0。
    """

    n = float(np.linalg.norm(v))
    if n < 1e-12:
        return np.zeros(3, dtype=np.float64)
    return v / n


def as_points(value: np.ndarray | None) -> np.ndarray | None:
    """确认输入是不是 N x 3 的点云数组。"""

    if value is None:
        return None
    arr = np.asarray(value, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 3:
        return None
    return arr


def apply_right_mount_flips(points: np.ndarray, args: argparse.Namespace) -> np.ndarray:
    """根据命令行参数，对右侧传感器的局部坐标轴做镜像翻转。

    这个函数只处理右侧指尖。左侧指尖作为当前显示坐标的参考，不在这里翻转。
    """

    out = points.copy()
    if args.right_flip_x:
        out[:, 0] *= -1.0
    if args.right_flip_y:
        out[:, 1] *= -1.0
    if args.right_flip_z:
        out[:, 2] *= -1.0
    return out


def transform_points(points: np.ndarray, side: str, separation: float, args: argparse.Namespace) -> np.ndarray:
    """把 Tac3D 局部坐标系里的点转换到 Rerun 统一显示坐标系。

    Tac3D 每个指尖都有自己的局部坐标系。为了在 Rerun 里看起来像真实夹爪，
    我们需要把左、右两个指尖都变换到同一个“夹爪显示坐标系”里。
    """

    local = points.copy()
    if side == "right":
        local = apply_right_mount_flips(local, args)

    if args.layout == "native":
        # native 模式不改变传感器自己的坐标方向，只把左右点云在 X 方向错开。
        # 这个模式适合排查原始数据，但不适合直观看夹爪夹持关系。
        out = local
        if side == "right":
            out[:, 0] += separation / 2.0
        else:
            out[:, 0] -= separation / 2.0
        return out

    # 默认使用夹爪显示坐标系，也就是你截图里希望看到的摆放方式:
    #   屏幕右侧 = 世界坐标 X+
    #   屏幕里面 = 世界坐标 Y+
    #   屏幕上方 = 世界坐标 Z+
    #
    # 左侧指尖 DM1-GWM0066:
    #   传感器局部 X+ -> 屏幕向下
    #   传感器局部 Y+ -> 屏幕里面
    #   传感器局部 Z+ -> 屏幕右侧
    #
    # 右侧指尖 DM1-GWM0058:
    #   传感器局部 X+ -> 屏幕向下
    #   传感器局部 Y+ -> 屏幕外面
    #   传感器局部 Z+ -> 屏幕左侧
    #
    # 注意：这只是“方便观察的夹爪显示坐标系”，不是机械臂末端坐标系标定。
    out = np.empty_like(local)
    if side == "right":
        # 右侧: local Z+ 要显示成屏幕左侧，所以 world X = -local Z。
        # 右侧: local Y+ 要显示成屏幕外面，所以 world Y = -local Y。
        # 两个指尖的 local X+ 都要显示成屏幕向下，所以 world Z = -local X。
        out[:, 0] = separation / 2.0 - local[:, 2]
        out[:, 1] = -local[:, 1]
        out[:, 2] = -local[:, 0]
    else:
        # 左侧: local Z+ 要显示成屏幕右侧，所以 world X = +local Z。
        # 左侧: local Y+ 要显示成屏幕里面，所以 world Y = +local Y。
        # 两个指尖的 local X+ 都要显示成屏幕向下，所以 world Z = -local X。
        out[:, 0] = -separation / 2.0 + local[:, 2]
        out[:, 1] = local[:, 1]
        out[:, 2] = -local[:, 0]
    return out


def transform_vector(vec: np.ndarray, side: str, args: argparse.Namespace) -> np.ndarray:
    """把方向向量从传感器局部坐标系转换到统一显示坐标系。

    点的位置需要平移和旋转；方向向量只需要旋转/翻转，不需要加左右间距。
    所以这里和 transform_points 的公式很像，但没有 separation。
    """

    local = vec.astype(np.float64).copy()
    if side == "right":
        if args.right_flip_x:
            local[0] *= -1.0
        if args.right_flip_y:
            local[1] *= -1.0
        if args.right_flip_z:
            local[2] *= -1.0

    if args.layout == "native":
        return local

    if side == "right":
        return np.array([-local[2], -local[1], -local[0]], dtype=np.float64)
    return np.array([local[2], local[1], -local[0]], dtype=np.float64)


def contact_score(frame: Tac3DFrame, mode: str) -> tuple[np.ndarray | None, str]:
    """计算每个点的接触强度 score。

    score 是后面筛选接触区域的依据。当前有两种选择:
    1. displacement: 用每个点的形变量大小，适合看接触造成的表面变形。
    2. force: 用每个点的分布力大小，适合看力比较明显的接触。

    auto 模式会优先使用 displacement，因为你现在关心的是轴压在指尖上造成的表面形态。
    """

    if mode in ("auto", "displacement") and frame.displacements is not None:
        disp = as_points(frame.displacements)
        if disp is not None:
            return np.linalg.norm(disp, axis=1), "displacement"

    if mode in ("auto", "force") and frame.forces is not None:
        forces = as_points(frame.forces)
        if forces is not None:
            return np.linalg.norm(forces, axis=1), "force"

    return None, "none"


def estimate_contact(frame: Tac3DFrame, args: argparse.Namespace) -> ContactEstimate | None:
    """从单个指尖的一帧数据中估计接触区域和接触线。

    核心步骤:
    1. 取出指尖表面的 3D 点云。
    2. 给每个点计算接触强度 score。
    3. 根据选点方法选出或加权接触区域。
    4. 对接触区域做 PCA，得到最主要的延展方向，也就是接触线方向。
    """

    points = as_points(frame.positions)
    if points is None:
        return None

    score, score_name = contact_score(frame, args.contact_mode)
    if score is None or len(score) != len(points):
        return None

    score_max = float(np.max(score)) if score.size else 0.0
    if args.contact_selection == "percentile" and score_max < args.min_score:
        # 如果所有点的接触强度都很小，说明没有可靠接触。
        # 这时不做 PCA 拟合，避免把噪声误认为圆轴接触线。
        mask = np.zeros(len(points), dtype=bool)
        return empty_contact(points, mask, score, score_name, score_max, frame)

    contact_weights: np.ndarray | None = None

    if args.contact_selection == "weighted":
        # 加权法: 死区以下权重为 0，死区以上的点连续参与 PCA。
        # 这样可以避免某个点刚好跨过阈值时，从“完全不参与”突然变成“等权参与”。
        deadzone = max(float(args.deformed_min_score), 0.0)
        weight_power = max(float(args.weight_power), 1e-6)
        weights = np.maximum(score - deadzone, 0.0) ** weight_power
        mask = weights > 0.0
        if int(mask.sum()) < args.min_contact_points or float(np.sum(weights)) <= 1e-12:
            return empty_contact(points, mask, score, score_name, score_max, frame)
        contact_weights = weights[mask]
    elif args.contact_selection == "threshold":
        # 阈值法: 所有超过阈值的点都参与 PCA，不再只取最高的 15%。
        # 这样更符合“每一个有形变的点都参与估计”的思路。
        threshold = max(float(args.deformed_min_score), 0.0)
        mask = score >= threshold
        if int(mask.sum()) < args.min_contact_points:
            return empty_contact(points, mask, score, score_name, score_max, frame)
    else:
        # percentile 是百分位数。
        # contact_percentile = 85，意思是只保留接触强度排名最高的 15% 点。
        threshold = float(np.percentile(score, args.contact_percentile))
        mask = score >= threshold
        if int(mask.sum()) < args.min_contact_points:
            # 如果按百分位筛出来的点太少，就退一步直接取 score 最大的若干点。
            # 这样可以保证 PCA 至少有足够的点参与计算。
            top_n = min(args.min_contact_points, len(points))
            top_idx = np.argsort(score)[-top_n:]
            mask = np.zeros(len(points), dtype=bool)
            mask[top_idx] = True

    contact_points = points[mask]
    if len(contact_points) < 3:
        return empty_contact(points, mask, score, score_name, score_max, frame)

    if contact_weights is None:
        center = np.mean(contact_points, axis=0)
    else:
        center = np.average(contact_points, axis=0, weights=contact_weights)
    centered = contact_points - center

    # PCA 的核心是看点云在哪个方向上分布最“长”。
    # 协方差矩阵 cov 描述接触点在 x/y/z 三个方向上的分布关系。
    if contact_weights is None:
        cov = centered.T @ centered / max(len(contact_points) - 1, 1)
    else:
        normalized_weights = contact_weights / max(float(np.sum(contact_weights)), 1e-12)
        cov = (centered * normalized_weights[:, None]).T @ centered

    # eigh 会把协方差矩阵分解成特征值和特征向量。
    # 特征值越大，说明点云沿对应特征向量方向展开得越明显。
    eigvals, eigvecs = np.linalg.eigh(cov)
    order = np.argsort(eigvals)[::-1]
    eigvals = eigvals[order]
    eigvecs = eigvecs[:, order]

    # 最大特征值对应的特征向量，就是接触区域的主方向。
    # 对圆柱夹持来说，这个方向可以近似看成圆轴在指尖表面的接触线方向。
    direction = normalize(eigvecs[:, 0])

    # 第二大特征值的平方根可以粗略表示接触带宽。
    # 这个值不是精确直径，只是一个 proxy，用来观察接触区域宽窄变化。
    line_width = float(np.sqrt(max(eigvals[1], 0.0))) if len(eigvals) > 1 else 0.0

    # confidence 越接近 1，说明接触点越像一条线。
    # 如果接触点接近圆形或散乱，最大特征值占比会下降，confidence 也会下降。
    confidence = float(eigvals[0] / max(float(np.sum(eigvals)), 1e-12))

    return ContactEstimate(
        has_contact=True,
        center=center,
        direction=direction,
        contact_points=contact_points,
        mask=mask,
        score=score,
        score_name=score_name,
        score_max=score_max,
        line_width=line_width,
        contact_count=int(mask.sum()),
        confidence=confidence,
        force_norm=vector_norm(frame.resultant_force),
        moment_norm=vector_norm(frame.resultant_moment),
    )


def empty_contact(
    points: np.ndarray,
    mask: np.ndarray,
    score: np.ndarray,
    score_name: str,
    score_max: float,
    frame: Tac3DFrame,
) -> ContactEstimate:
    """构造“没有可靠接触”的结果。

    这样主循环不用到处判断 None，仍然可以在 Rerun 里显示基础点云和状态。
    """

    return ContactEstimate(
        has_contact=False,
        center=np.mean(points, axis=0),
        direction=np.array([0.0, 1.0, 0.0]),
        contact_points=points[mask],
        mask=mask,
        score=score,
        score_name=score_name,
        score_max=score_max,
        line_width=0.0,
        contact_count=int(mask.sum()),
        confidence=0.0,
        force_norm=vector_norm(frame.resultant_force),
        moment_norm=vector_norm(frame.resultant_moment),
    )


def vector_norm(value: np.ndarray | None) -> float:
    """计算向量前三个元素的模长。"""

    if value is None:
        return 0.0
    return float(np.linalg.norm(np.asarray(value).reshape(-1)[:3]))


def vector3_or_none(value: np.ndarray | None) -> np.ndarray | None:
    """把 SDK 里的向量整理成长度为 3 的 numpy 数组。"""

    if value is None:
        return None
    arr = np.asarray(value, dtype=np.float64).reshape(-1)
    if arr.size < 3:
        return None
    return arr[:3]


def log_wrench_metrics(side: str, frame: Tac3DFrame, args: argparse.Namespace) -> None:
    """把合力和合力矩写入 Rerun。

    这里的 wrench 是机器人里常用的说法，表示“力 + 力矩”。
    Force 用 N，Moment 用 N*mm。
    为了和 Rerun 里的点云方向一致，这里会把 Tac3D 局部坐标转换到显示坐标系。
    """

    raw_force = vector3_or_none(frame.resultant_force)
    raw_moment = vector3_or_none(frame.resultant_moment)
    if raw_force is None and raw_moment is None:
        return

    if raw_force is not None:
        force = transform_vector(raw_force, side, args)
    else:
        force = np.zeros(3, dtype=np.float64)

    if raw_moment is not None:
        moment = transform_vector(raw_moment, side, args)
    else:
        moment = np.zeros(3, dtype=np.float64)

    force_norm = float(np.linalg.norm(force))
    moment_norm = float(np.linalg.norm(moment))

    rr.log(f"metrics/{side}/force_norm_n", rr.Scalars(force_norm))
    rr.log(f"metrics/{side}/force_x_n", rr.Scalars(float(force[0])))
    rr.log(f"metrics/{side}/force_y_n", rr.Scalars(float(force[1])))
    rr.log(f"metrics/{side}/force_z_n", rr.Scalars(float(force[2])))
    rr.log(f"metrics/{side}/moment_norm_nmm", rr.Scalars(moment_norm))
    rr.log(f"metrics/{side}/moment_rx_nmm", rr.Scalars(float(moment[0])))
    rr.log(f"metrics/{side}/moment_ry_nmm", rr.Scalars(float(moment[1])))
    rr.log(f"metrics/{side}/moment_rz_nmm", rr.Scalars(float(moment[2])))

    # TextDocument 会在 Rerun 里形成一个可选中的文本实体。
    # Rerun 目前不是固定屏幕 HUD，所以不能保证它永远贴在 3D 视图左上角。
    # 但它适合显示每一帧的数值摘要，也不会因为中文字体缺失变成方块。
    rr.log(
        f"wrench/{side}",
        rr.TextDocument(
            "\n".join(
                [
                    f"# {side.upper()} wrench",
                    "",
                    "Display-frame components",
                    "",
                    "Force [N]",
                    f"- |F| = {force_norm:.4f}",
                    f"- Fx  = {force[0]: .4f}",
                    f"- Fy  = {force[1]: .4f}",
                    f"- Fz  = {force[2]: .4f}",
                    "",
                    "Moment [N*mm]",
                    f"- |M| = {moment_norm:.4f}",
                    f"- Rx  = {moment[0]: .4f}",
                    f"- Ry  = {moment[1]: .4f}",
                    f"- Rz  = {moment[2]: .4f}",
                ]
            ),
            media_type="text/markdown",
        ),
    )


def colors_from_score(score: np.ndarray, contact_mask: np.ndarray) -> np.ndarray:
    """根据接触强度给点云上色。

    普通点会按接触强度从蓝/绿过渡到红色。
    被选中的接触点会强制显示成更醒目的红色。
    """

    if score.size == 0:
        return np.empty((0, 4), dtype=np.uint8)

    # 用 5% 和 98% 分位数做归一化，可以减少极端噪声点对颜色范围的影响。
    hi = float(np.percentile(score, 98))
    lo = float(np.percentile(score, 5))
    normed = np.clip((score - lo) / max(hi - lo, 1e-12), 0.0, 1.0)
    colors = np.zeros((len(score), 4), dtype=np.uint8)
    colors[:, 0] = (40 + 215 * normed).astype(np.uint8)
    colors[:, 1] = (120 + 90 * (1.0 - normed)).astype(np.uint8)
    colors[:, 2] = (220 * (1.0 - normed)).astype(np.uint8)
    colors[:, 3] = 255
    colors[contact_mask] = np.array([255, 48, 32, 255], dtype=np.uint8)
    return colors


def line_strip(center: np.ndarray, direction: np.ndarray, length: float) -> list[list[float]]:
    """用中心点、方向、长度生成一条 3D 线段。"""

    d = normalize(direction)
    half = d * length * 0.5
    return [(center - half).tolist(), (center + half).tolist()]


def align_direction(reference: np.ndarray, candidate: np.ndarray) -> np.ndarray:
    """让两条方向向量尽量朝同一个方向。

    PCA 拟合出来的是“轴线方向”，它本身没有正负之分。
    例如 [1, 0, 0] 和 [-1, 0, 0] 表示同一条线。
    融合左右接触线前，需要先把方向符号对齐。
    """

    if float(np.dot(reference, candidate)) < 0.0:
        return -candidate
    return candidate


def apply_axis_ema(
    center: np.ndarray,
    direction: np.ndarray,
    state: AxisEmaState,
    alpha: float,
) -> tuple[np.ndarray, np.ndarray, float, bool]:
    """Smooth the fused shaft center and direction with EMA."""

    alpha = float(np.clip(alpha, 0.0, 1.0))
    if alpha <= 0.0:
        state.center = center.copy()
        state.direction = direction.copy()
        return center, direction, alpha, False

    if state.center is None or state.direction is None:
        state.center = center.copy()
        state.direction = direction.copy()
        return center, direction, alpha, False

    direction = align_direction(state.direction, direction)
    filtered_center = alpha * center + (1.0 - alpha) * state.center
    filtered_direction = normalize(alpha * direction + (1.0 - alpha) * state.direction)
    if np.linalg.norm(filtered_direction) < 1e-9:
        filtered_direction = direction

    state.center = filtered_center
    state.direction = filtered_direction
    return filtered_center, filtered_direction, alpha, alpha < 1.0


def log_sensor(
    side: str,
    frame: Tac3DFrame,
    est: ContactEstimate,
    args: argparse.Namespace,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """把单个指尖的数据写入 Rerun。

    这个函数负责显示:
    - 指尖表面点云
    - 被选中的接触点
    - 该指尖拟合出的接触线
    - Tac3D SDK 给出的合力箭头
    - 一些实时指标，例如接触点数量和置信度
    """

    points = as_points(frame.positions)
    if points is None:
        return None, None

    # 先把传感器局部坐标转换到统一显示坐标，然后记录到 Rerun 的 world/left 或 world/right 路径。
    world_points = transform_points(points, side, args.separation, args)
    colors = colors_from_score(est.score, est.mask)
    rr.log(f"world/{side}/surface", rr.Points3D(world_points, colors=colors, radii=0.55))

    if est.contact_count:
        # contact_points 用更大的红点显示，方便看出算法当前选中了哪些点作为接触区域。
        contact_points = transform_points(points[est.mask], side, args.separation, args)
        rr.log(
            f"world/{side}/contact_points",
            rr.Points3D(contact_points, colors=[255, 0, 0, 255], radii=1.5),
        )

    center = transform_points(est.center.reshape(1, 3), side, args.separation, args)[0]
    direction = transform_vector(est.direction, side, args)
    if est.has_contact:
        # 绿色线段是单个指尖上拟合出的接触线，不是最终融合后的圆轴线。
        rr.log(
            f"world/{side}/contact_line",
            rr.LineStrips3D([line_strip(center, direction, args.axis_length * 0.65)], colors=[0, 255, 80, 255], radii=1.2),
        )

    if frame.resultant_force is not None:
        # 紫色箭头是 Tac3D SDK 给出的合力方向。
        # force_scale 只是为了让箭头在 Rerun 里看得清楚，不改变原始力数据。
        force_raw = vector3_or_none(frame.resultant_force)
        force = transform_vector(force_raw, side, args) if force_raw is not None else np.zeros(3, dtype=np.float64)
        if np.linalg.norm(force) > 1e-9:
            rr.log(
                f"world/{side}/resultant_force",
                rr.Arrows3D(
                    origins=[center.tolist()],
                    vectors=[(force * args.force_scale).tolist()],
                    colors=[255, 0, 255, 255],
                    radii=1.0,
                ),
            )

    log_wrench_metrics(side, frame, args)

    rr.log(f"metrics/{side}/contact_score_max", rr.Scalars(est.score_max))
    rr.log(f"metrics/{side}/contact_count", rr.Scalars(est.contact_count))
    rr.log(f"metrics/{side}/confidence", rr.Scalars(est.confidence))
    return center, direction


def log_fused_axis(
    left: tuple[np.ndarray | None, np.ndarray | None, ContactEstimate | None],
    right: tuple[np.ndarray | None, np.ndarray | None, ContactEstimate | None],
    args: argparse.Namespace,
    ema_state: AxisEmaState,
) -> None:
    """把左右两个指尖的接触线融合成一个圆轴姿态估计。

    当前融合方法是一个轻量级几何方法:
    1. 左右两侧都必须检测到可靠接触。
    2. 先把右侧接触线方向和左侧方向对齐。
    3. 对两个方向求平均，得到蓝色的圆轴方向估计。
    4. 圆轴中心暂时取左右接触中心的中点。

    这不是完整的圆柱几何优化，也没有把 8.8 mm 直径作为硬约束。
    后续如果要做更精确估计，可以在这里加入直径约束和安装误差标定。
    """

    left_center, left_dir, left_est = left
    right_center, right_dir, right_est = right
    if left_center is None or right_center is None or left_dir is None or right_dir is None:
        ema_state.center = None
        ema_state.direction = None
        return
    if left_est is None or right_est is None or not (left_est.has_contact and right_est.has_contact):
        ema_state.center = None
        ema_state.direction = None
        return

    right_dir = align_direction(left_dir, right_dir)
    axis_dir = normalize(left_dir + right_dir)
    if np.linalg.norm(axis_dir) < 1e-9:
        axis_dir = normalize(left_dir)
    axis_center = 0.5 * (left_center + right_center)
    raw_axis_dir = axis_dir.copy()
    raw_axis_center = axis_center.copy()

    if args.axis_filter == "ema":
        axis_center, axis_dir, ema_alpha, ema_applied = apply_axis_ema(
            raw_axis_center,
            raw_axis_dir,
            ema_state,
            args.ema_alpha,
        )
    else:
        ema_state.center = raw_axis_center.copy()
        ema_state.direction = raw_axis_dir.copy()
        ema_alpha = 0.0
        ema_applied = False

    if 0.0 < ema_alpha < 1.0:
        rr.log(
            "world/raw_shaft_axis",
            rr.LineStrips3D(
                [line_strip(raw_axis_center, raw_axis_dir, args.axis_length)],
                colors=[160, 160, 160, 140],
                radii=1.0,
            ),
        )

    # 蓝色线段是最终融合出来的圆轴方向估计。开启 EMA 时，这里显示的是平滑后的结果。
    rr.log(
        "world/estimated_shaft_axis",
        rr.LineStrips3D([line_strip(axis_center, axis_dir, args.axis_length)], colors=[32, 128, 255, 255], radii=2.5),
    )

    # yaw / pitch 是把 3D 方向向量转成更容易观察的角度。
    # yaw 近似表示在水平平面内转了多少度，pitch 表示向上/向下倾斜多少度。
    raw_yaw = float(np.degrees(np.arctan2(raw_axis_dir[1], raw_axis_dir[0])))
    raw_pitch = float(np.degrees(np.arctan2(raw_axis_dir[2], np.linalg.norm(raw_axis_dir[:2]))))
    yaw = float(np.degrees(np.arctan2(axis_dir[1], axis_dir[0])))
    pitch = float(np.degrees(np.arctan2(axis_dir[2], np.linalg.norm(axis_dir[:2]))))
    confidence = 0.5 * (left_est.confidence + right_est.confidence)

    # diameter_proxy 只是两侧接触带宽的粗略加和。
    # 它可以观察趋势，但不能直接当作真实圆轴直径。
    diameter_proxy = left_est.line_width + right_est.line_width

    rr.log("metrics/fused/yaw_deg", rr.Scalars(yaw))
    rr.log("metrics/fused/pitch_deg", rr.Scalars(pitch))
    rr.log("metrics/fused/raw_yaw_deg", rr.Scalars(raw_yaw))
    rr.log("metrics/fused/raw_pitch_deg", rr.Scalars(raw_pitch))
    rr.log("metrics/fused/axis_filter_ema", rr.Scalars(1.0 if args.axis_filter == "ema" else 0.0))
    rr.log("metrics/fused/ema_alpha", rr.Scalars(ema_alpha))
    rr.log("metrics/fused/ema_applied", rr.Scalars(1.0 if ema_applied else 0.0))
    rr.log("metrics/fused/confidence", rr.Scalars(confidence))
    rr.log("metrics/fused/diameter_proxy", rr.Scalars(diameter_proxy))
    rr.log(
        "status/axis",
        rr.TextLog(
            f"axis_dir={axis_dir.round(3).tolist()} pitch={pitch:.1f}deg yaw={yaw:.1f}deg "
            f"raw_pitch={raw_pitch:.1f}deg raw_yaw={raw_yaw:.1f}deg "
            f"axis_filter={args.axis_filter} ema_alpha={ema_alpha:.2f} "
            f"conf={confidence:.2f} diameter_proxy={diameter_proxy:.3f}",
            level="INFO",
        ),
    )


def maybe_calibrate(sensor: Any, latest: dict[str, Tac3DFrame], sns: list[str]) -> None:
    """调用 Tac3D SDK 的零点校准。

    这个操作应该在两个指尖都没有接触任何物体时执行。
    如果夹着东西做零点校准，后续形变量和力的基准都会错。
    """

    print("等待两个 Tac3D 指尖都有数据后再执行 SDK 零点校准...")
    while not all(sn in latest for sn in sns):
        time.sleep(0.2)
    print("正在发送 Tac3D SDK 零点校准命令。请确认两个指尖都没有接触物体。")
    for sn in sns:
        sensor.calibrate(sn)
        time.sleep(0.1)


def main() -> None:
    """程序入口。

    主循环做四件事:
    1. 从 Tac3D 回调队列里取出最新数据。
    2. 分别估计左右指尖的接触区域和接触线。
    3. 把左右接触线融合成圆轴姿态估计。
    4. 把点云、线段、箭头和指标写入 Rerun。
    """

    args = parse_args()
    left_sn, right_sn = (args.right_sn, args.left_sn) if args.swap else (args.left_sn, args.right_sn)
    sns = [left_sn, right_sn]

    pytac3d = import_pytac3d(args.sdk_pytac3d_dir)
    print("PyTac3D version:", getattr(pytac3d, "PYTAC3D_VERSION", "unknown"))
    print(f"正在监听 UDP 端口 {args.port}。期望的传感器: left={left_sn}, right={right_sn}")

    # Tac3D 的 Sensor 对象负责监听 UDP 数据，并在收到数据后调用 store.callback。
    store = LatestFrameStore(set(sns), max_queue_size=512)
    sensor = pytac3d.Sensor(recvCallback=store.callback, port=args.port, maxQSize=5, callbackParam=None)

    # latest 保存每个传感器最近收到的一帧数据。
    # key 是 SN，value 是 Tac3DFrame。
    latest: dict[str, Tac3DFrame] = {}
    axis_ema_state = AxisEmaState()

    rr.init("tac3d_peg_3dpose_viewer", spawn=args.spawn_rerun)
    rr.log(
        "status/help",
        rr.TextLog(
            "Red points are contact candidates. Green lines are per-fingertip contact axes. "
            f"Contact selection: {args.contact_selection}. "
            f"Deadzone: {args.deformed_min_score:.4f}. Weight power: {args.weight_power:.2f}. "
            f"Axis filter: {args.axis_filter}. "
            "The blue line is the fused shaft-axis estimate. "
            "The gray line is the raw fused estimate when EMA is enabled.",
            level="INFO",
        ),
        static=True,
    )
    rr.log(
        "status/display_frame",
        rr.TextLog(
            "Display frame: world X+ = screen right, world Y+ = into screen, world Z+ = screen up. "
            "Left DM1-GWM0066 local X+/Y+/Z+ = screen down/inside/right. "
            "Right DM1-GWM0058 local X+/Y+/Z+ = screen down/outside/left.",
            level="INFO",
        ),
        static=True,
    )
    rr.log(
        "status/shaft_diameter",
        rr.TextLog(
            f"Known shaft diameter reference: {args.shaft_diameter_mm:.2f} mm. "
            "The current axis estimate uses contact geometry; diameter is not a hard fitting constraint.",
            level="INFO",
        ),
        static=True,
    )
    rr.log(
        "world/display_axes",
        rr.Arrows3D(
            origins=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
            vectors=[[30.0, 0.0, 0.0], [0.0, 30.0, 0.0], [0.0, 0.0, 30.0]],
            colors=[[255, 64, 64, 255], [64, 255, 64, 255], [64, 128, 255, 255]],
            labels=["world X+: screen right", "world Y+: into screen", "world Z+: screen up"],
            show_labels=True,
            radii=1.0,
        ),
        static=True,
    )
    rr.log("metrics/fused/known_shaft_diameter_mm", rr.Scalars(args.shaft_diameter_mm), static=True)

    if args.calibrate_on_start:
        while not all(sn in latest for sn in sns):
            store.drain_latest(latest)
            time.sleep(0.05)
        maybe_calibrate(sensor, latest, sns)

    # perf_counter 是适合计时的高精度时钟。
    # frame_id 是写给 Rerun 的帧编号，用来让所有可视化数据按帧对齐。
    start = time.perf_counter()
    frame_id = 0
    period = 1.0 / max(args.fps, 1e-6)

    try:
        while args.duration <= 0 or (time.perf_counter() - start) < args.duration:
            loop_start = time.perf_counter()

            # 取出 Tac3D 回调队列中积累的数据，并更新 latest。
            store.drain_latest(latest)

            # 给 Rerun 设置时间轴。一个是离散帧编号，一个是真实时间戳。
            rr.set_time("frame", sequence=frame_id)
            rr.set_time("time", timestamp=time.time())

            left_tuple: tuple[np.ndarray | None, np.ndarray | None, ContactEstimate | None] = (None, None, None)
            right_tuple: tuple[np.ndarray | None, np.ndarray | None, ContactEstimate | None] = (None, None, None)

            for side, sn in (("left", left_sn), ("right", right_sn)):
                frame = latest.get(sn)
                if frame is None:
                    rr.log(f"status/{side}", rr.TextLog(f"Waiting for {side} sensor {sn}...", level="WARN"))
                    continue

                est = estimate_contact(frame, args)
                if est is None:
                    rr.log(f"status/{side}", rr.TextLog(f"{side} {sn}: missing 3D position/displacement/force fields", level="WARN"))
                    continue

                # 把单个指尖的数据写入 Rerun，并拿到转换后的接触中心和接触线方向。
                center, direction = log_sensor(side, frame, est, args)
                if side == "left":
                    left_tuple = (center, direction, est)
                else:
                    right_tuple = (center, direction, est)

                rr.log(
                    f"status/{side}",
                    rr.TextLog(
                        f"{side} {sn} frame={frame.index} {est.score_name}_max={est.score_max:.4f} "
                        f"contact={est.contact_count} conf={est.confidence:.2f} force={est.force_norm:.3f}",
                        level="INFO",
                    ),
                )

            # 等左右两个指尖都处理完，再融合成蓝色圆轴线。
            log_fused_axis(left_tuple, right_tuple, args, axis_ema_state)
            rr.log("metrics/system/callback_errors", rr.Scalars(store.callback_errors))
            rr.log("metrics/system/queue_dropped", rr.Scalars(store.queue_dropped))

            frame_id += 1

            # 控制循环频率，让 Rerun 更新接近 --fps 指定的速度。
            sleep_s = period - (time.perf_counter() - loop_start)
            if sleep_s > 0:
                time.sleep(sleep_s)
    except KeyboardInterrupt:
        print("已停止。")


if __name__ == "__main__":
    main()

# D:/Anaconda_envs/envs/lerobot/python.exe Tac3d\dual_tac3d_axis_viewer.py
