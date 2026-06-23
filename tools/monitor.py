#!/usr/bin/env python3
"""
NPU & GPU 实时占用率监控 — Orange Pi 5 Plus (RK3588)

数据来源:
  GPU: /sys/class/devfreq/fb000000.gpu/   (Mali G610 MP4)
  NPU: /sys/class/devfreq/fdab0000.npu/   (Rockchip RK3588 NPU, 6 TOPS)
  温度: /sys/class/thermal/thermal_zone{5,6}/temp

用法:
  ./monitor.py              # 每秒刷新，无限运行
  ./monitor.py -i 0.5       # 每 0.5 秒刷新
  ./monitor.py -n 100       # 采样 100 次后退出
  ./monitor.py --no-color   # 纯文本 (适合日志/重定向)
"""

import argparse
import os
import signal
import sys
import time
from pathlib import Path


# ═══════════════════════════════════════════════════════════════════════════
# 硬件接口
# ═══════════════════════════════════════════════════════════════════════════

class DevfreqDevice:
    """通过 Linux sysfs 读取设备利用率、频率与温度

    利用率来源: runtime PM active_time 增量 (硬件真实使用时间)
      辅助参考: devfreq load (驱动层报告, RK3588 NPU 上可能不准)
    """

    def __init__(self, name: str, devfreq_path: str, power_path: str,
                 thermal_path: str | None = None):
        self.name = name
        self.df_base = Path(devfreq_path)
        self.pm_base = Path(power_path)
        self.thermal = Path(thermal_path) if thermal_path else None

        # 上一轮 active_time 计数器值 (ms)
        self._prev_active: int | None = None
        self._prev_ts: float | None = None

    # ── 真实利用率: runtime PM ──────────────────────────────────────

    def read_active_time(self) -> int:
        """读取 runtime active 累计时间 (ms)"""
        return int((self.pm_base / "runtime_active_time").read_text().strip())

    def read_status(self) -> str:
        """读取 runtime 状态: active / suspended / resuming / suspending"""
        return (self.pm_base / "runtime_status").read_text().strip()

    def read_usage(self) -> int:
        """读取 runtime_usage 引用计数 (>0 表示有用户在用)"""
        return int((self.pm_base / "runtime_usage").read_text().strip())

    def read_util(self) -> tuple[float, bool]:
        """返回 (真实利用率%, 是否可信)

        通过 runtime_active_time 增量 / 实际时间间隔 计算。
        首次调用返回 0 且不可信。
        """
        now = time.time()
        active = self.read_active_time()

        if self._prev_active is None or self._prev_ts is None:
            self._prev_active = active
            self._prev_ts = now
            return 0.0, False

        dt_active = active - self._prev_active
        dt_real = (now - self._prev_ts) * 1000  # → ms

        self._prev_active = active
        self._prev_ts = now

        if dt_real <= 0:
            return 0.0, False

        util = max(0.0, min(100.0, dt_active / dt_real * 100))
        return util, True

    # ── 频率 ──────────────────────────────────────────────────────

    def read_freq(self) -> int:
        """返回当前频率 (MHz)"""
        raw = (self.df_base / "cur_freq").read_text().strip()
        return int(raw) // 1_000_000

    def read_devfreq_load(self) -> int:
        """返回 devfreq 报告的负载 (可能不准, 仅参考)"""
        raw = (self.df_base / "load").read_text().strip()
        return int(raw.split("@")[0])

    # ── 温度 ──────────────────────────────────────────────────────

    def read_temp(self) -> float | None:
        """返回温度(°C)，不可用时返回 None"""
        if self.thermal and self.thermal.exists():
            return int(self.thermal.read_text().strip()) / 1000.0
        return None


# ═══════════════════════════════════════════════════════════════════════════
# ANSI 样式定义
# ═══════════════════════════════════════════════════════════════════════════

class S:
    """终端 ANSI 样式常量"""

    RST  = "\033[0m"
    BLD  = "\033[1m"
    DIM  = "\033[2m"

    # 前景色 (普通)
    RED   = "\033[31m"
    GRN   = "\033[32m"
    YEL   = "\033[33m"
    BLU   = "\033[34m"
    MAG   = "\033[35m"
    CYN   = "\033[36m"
    WHT   = "\033[37m"

    # 前景色 (亮色)
    BRED   = "\033[91m"
    BGRN   = "\033[92m"
    BYEL   = "\033[93m"
    BBLU   = "\033[94m"
    BMAG   = "\033[95m"
    BCYN   = "\033[96m"

    # 背景色 (用于利用率柱状条)
    BG_EMPTY = "\033[48;5;236m"   # 深灰 (空闲部分)
    BG_LOW   = "\033[48;5;34m"    # 深绿  (0-29%)
    BG_MID   = "\033[48;5;220m"   # 金黄 (30-69%)
    BG_HIGH  = "\033[48;5;196m"   # 红色  (70-100%)

    @staticmethod
    def bar_bg(util: int) -> str:
        if util < 30:   return S.BG_LOW
        if util < 70:   return S.BG_MID
        return S.BG_HIGH

    @staticmethod
    def util_fg(util: int) -> str:
        if util < 30:   return S.GRN
        if util < 70:   return S.YEL
        return S.RED

    @staticmethod
    def temp_fg(temp: float) -> str:
        if temp < 50:   return S.GRN
        if temp < 70:   return S.YEL
        return S.RED

    @classmethod
    def disable_all(cls):
        """禁用所有 ANSI 转义 (用于 --no-color)"""
        for attr in dir(cls):
            if not attr.startswith("_") and isinstance(getattr(cls, attr), str):
                setattr(cls, attr, "")


# ═══════════════════════════════════════════════════════════════════════════
# 渲染函数
# ═══════════════════════════════════════════════════════════════════════════

def _bar(util: int, width: int) -> str:
    """绘制彩色柱状条

    Args:
        util:  利用率 0-100
        width: 柱状条宽度 (字符数, 不含边框)
    Returns:
        ANSI 转义字符串 (不含 RESET)
    """
    filled = round(width * util / 100)
    empty = width - filled
    bg = S.bar_bg(util)
    parts = []
    if filled > 0:
        parts.append(f"{bg}{' ' * filled}")
    if empty > 0:
        parts.append(f"{S.BG_EMPTY}{' ' * empty}")
    parts.append(S.RST)
    return "".join(parts)


def _spark1(history: list[int], width: int, color: str) -> str:
    """单行迷你趋势图 (sparkline)

    Args:
        history: 利用率历史序列
        width:   最大列数
        color:   ANSI 前景色
    Returns:
        单行 ANSI 字符串，用 Unicode 方块表示利用率高低
    """
    if len(history) < 2:
        return ""

    # 缩放 history 到 width 列 (最大池化)
    if len(history) <= width:
        scaled = history
    else:
        scaled = []
        ratio = len(history) / width
        for i in range(width):
            lo = int(i * ratio)
            hi = int((i + 1) * ratio)
            scaled.append(max(history[lo:max(lo + 1, hi)]))

    # 8 级梯度: ▁▂▃▄▅▆▇█
    ticks = " ▁▂▃▄▅▆▇█"
    line = ""
    for val in scaled:
        idx = round(val / 100 * 8)
        block = ticks[idx]
        if idx > 0:
            line += f"{color}{block}{S.RST}"
        else:
            line += " "
    return line


def _status_icon(status: str, usage: int) -> str:
    """返回设备电源状态的图标/标签"""
    if status == "active":
        return f"{S.BGRN}● active{S.RST}"
    elif status == "suspended":
        if usage > 0:
            return f"{S.YEL}◉ susp({usage}){S.RST}"
        return f"{S.DIM}○ sleep{S.RST}"
    elif status == "resuming":
        return f"{S.YEL}◐ resume{S.RST}"
    elif status == "suspending":
        return f"{S.YEL}◑ suspend{S.RST}"
    return f"{S.DIM}?{status}{S.RST}"


def _freq_str(mhz: int) -> str:
    """格式化频率"""
    if mhz >= 1000:
        return f"{mhz / 1000:.1f} GHz"
    return f"{mhz:4d} MHz"


# ═══════════════════════════════════════════════════════════════════════════
# 监控器
# ═══════════════════════════════════════════════════════════════════════════

class Monitor:

    MAX_HISTORY = 200   # 最多保留的历史样本数

    def __init__(self, interval: float = 1.0):
        self.interval = interval

        self.gpu = DevfreqDevice(
            "GPU",
            devfreq_path="/sys/class/devfreq/fb000000.gpu",
            power_path="/sys/devices/platform/fb000000.gpu/power",
            thermal_path="/sys/class/thermal/thermal_zone5/temp",
        )
        self.npu = DevfreqDevice(
            "NPU",
            devfreq_path="/sys/class/devfreq/fdab0000.npu",
            power_path="/sys/devices/platform/fdab0000.npu/power",
            thermal_path="/sys/class/thermal/thermal_zone6/temp",
        )

        self.gpu_hist: list[int] = []
        self.npu_hist: list[int] = []

        self.t0 = time.time()
        self.count = 0
        self.gpu_peak = 0
        self.npu_peak = 0
        self.gpu_tpeak = 0.0
        self.npu_tpeak = 0.0

    # ── 数据采集 ──────────────────────────────────────────────────────

    def sample(self) -> dict:
        # 真实利用率 (runtime PM active_time 增量)
        gu, gu_ok = self.gpu.read_util()
        nu, nu_ok = self.npu.read_util()

        # 频率
        gf = self.gpu.read_freq()
        nf = self.npu.read_freq()

        # devfreq 报告值 (仅参考)
        gu_df = self.gpu.read_devfreq_load()
        nu_df = self.npu.read_devfreq_load()

        # 状态
        gs = self.gpu.read_status()
        ns = self.npu.read_status()
        gus = self.gpu.read_usage()
        nus = self.npu.read_usage()

        # 温度
        gt = self.gpu.read_temp()
        nt = self.npu.read_temp()

        self.gpu_hist.append(int(gu))
        self.npu_hist.append(int(nu))
        if len(self.gpu_hist) > self.MAX_HISTORY:
            self.gpu_hist = self.gpu_hist[-self.MAX_HISTORY:]
            self.npu_hist = self.npu_hist[-self.MAX_HISTORY:]

        self.count += 1
        if gu > self.gpu_peak:   self.gpu_peak = int(gu)
        if nu > self.npu_peak:   self.npu_peak = int(nu)
        if gt and gt > self.gpu_tpeak:  self.gpu_tpeak = gt
        if nt and nt > self.npu_tpeak:  self.npu_tpeak = nt

        return {"gu": gu, "gf": gf, "gt": gt, "gs": gs, "gus": gus, "gu_df": gu_df,
                "nu": nu, "nf": nf, "nt": nt, "ns": ns, "nus": nus, "nu_df": nu_df}

    # ── 渲染 ──────────────────────────────────────────────────────────

    def render(self, d: dict) -> str:
        """渲染整帧 TUI"""
        elapsed = time.time() - self.t0
        term_w = _term_width()

        # 柱状条宽度: 自适应终端宽度, 上限 30
        bar_w = max(12, min(30, term_w - 50))

        lines = []

        # ── 标题 ──
        em, es = divmod(int(elapsed), 60)
        eh, em = divmod(em, 60)
        elapsed_s = f"{eh:02d}:{em:02d}:{es:02d}" if eh else f"{em:02d}:{es:02d}"

        lines.append(
            f"{S.BLD}{S.BCYN}┌{'─' * 56}┐{S.RST}\n"
            f"{S.BLD}{S.BCYN}│{S.RST}  {S.BLD}NPU & GPU 实时监控{S.RST}"
            f"   samples: {self.count:<5}  elapsed: {elapsed_s:<7}"
            f"  interval: {self.interval:.1f}s"
            f"  {S.BLD}{S.BCYN}│{S.RST}\n"
            f"{S.BLD}{S.BCYN}└{'─' * 56}┘{S.RST}"
        )

        # ── 空行 ──
        lines.append("")

        # ── GPU 行 ──
        gu = int(d['gu'])
        gt_s = f" {S.temp_fg(d['gt'])}{d['gt']:.1f}°C{S.RST}" if d['gt'] else ""
        gs_label = _status_icon(d['gs'], d['gus'])
        lines.append(
            f" {S.BLD}{S.BBLU}GPU{S.RST} │{_bar(gu, bar_w)}│ "
            f"{S.util_fg(gu)}{S.BLD}{gu:3d}%{S.RST}  "
            f"{S.DIM}@{_freq_str(d['gf']):>9}{S.RST}"
            f"{gt_s}  {gs_label}"
        )

        # ── NPU 行 ──
        nu = int(d['nu'])
        nt_s = f" {S.temp_fg(d['nt'])}{d['nt']:.1f}°C{S.RST}" if d['nt'] else ""
        ns_label = _status_icon(d['ns'], d['nus'])
        lines.append(
            f" {S.BLD}{S.BMAG}NPU{S.RST} │{_bar(nu, bar_w)}│ "
            f"{S.util_fg(nu)}{S.BLD}{nu:3d}%{S.RST}  "
            f"{S.DIM}@{_freq_str(d['nf']):>9}{S.RST}"
            f"{nt_s}  {ns_label}"
        )

        # ── 历史趋势 ──
        if len(self.gpu_hist) >= 2:
            lines.append("")
            lines.append(f" {S.DIM}{'─' * (term_w - 2)}{S.RST}")
            lines.append(f" {S.BLD}history{S.RST} {S.DIM}(last {min(len(self.gpu_hist), 60)} samples){S.RST}")

            spark_w = max(10, min(len(self.gpu_hist), term_w - 20))

            gpu_line = _spark1(self.gpu_hist[-60:], spark_w, S.BBLU)
            npu_line = _spark1(self.npu_hist[-60:], spark_w, S.BMAG)

            lines.append(f" {S.BBLU}GPU{S.RST} {gpu_line}  {S.util_fg(self.gpu_hist[-1])}{self.gpu_hist[-1]:3d}%{S.RST}")
            lines.append(f" {S.BMAG}NPU{S.RST} {npu_line}  {S.util_fg(self.npu_hist[-1])}{self.npu_hist[-1]:3d}%{S.RST}")

        # ── 统计摘要 ──
        lines.append("")
        g_avg = sum(self.gpu_hist[-60:]) / max(len(self.gpu_hist[-60:]), 1)
        n_avg = sum(self.npu_hist[-60:]) / max(len(self.npu_hist[-60:]), 1)
        lines.append(
            f" {S.DIM}"
            f"avg │ GPU {g_avg:4.1f}%   NPU {n_avg:4.1f}%"
            f"   ║   peak │ GPU {S.util_fg(self.gpu_peak)}{self.gpu_peak:3d}%{S.DIM}   "
            f"NPU {S.util_fg(self.npu_peak)}{self.npu_peak:3d}%{S.DIM}"
            f"   ║   t.max │ GPU {self.gpu_tpeak:.0f}°C   NPU {self.npu_tpeak:.0f}°C"
            f"{S.RST}"
        )

        return "\n".join(lines)

    # ── 主循环 ────────────────────────────────────────────────────────

    def run(self, max_samples: int = 0):
        """运行监控循环"""

        # 隐藏光标
        _write("\033[?25l")

        def _quit(signum=None, frame=None):
            # 恢复光标 + 输出结束信息
            _write("\033[?25h")          # 显示光标
            _write("\033[2J\033[H")       # 清屏归位
            elapsed = time.time() - self.t0
            em, es = divmod(int(elapsed), 60)
            eh, em = divmod(em, 60)
            elapsed_s = f"{eh}h{em}m{es}s" if eh else f"{em}m{es}s" if em else f"{es}s"
            print(f"\n{S.DIM} 监控结束 — {self.count} 次采样, 运行 {elapsed_s}{S.RST}")
            print(f"   GPU peak: {self.gpu_peak}%  |  NPU peak: {self.npu_peak}%")
            if self.gpu_tpeak or self.npu_tpeak:
                print(f"   温度 max: GPU {self.gpu_tpeak:.0f}°C  NPU {self.npu_tpeak:.0f}°C")
            print()
            sys.exit(0)

        signal.signal(signal.SIGINT, _quit)
        signal.signal(signal.SIGTERM, _quit)

        try:
            while True:
                d = self.sample()
                frame = self.render(d)

                # 原地刷新: 光标归位 → 输出 → 清除尾部
                _write("\033[H")
                _write(frame)
                _write("\033[0J")

                if max_samples > 0 and self.count >= max_samples:
                    break
                time.sleep(self.interval)
        finally:
            _quit()


# ═══════════════════════════════════════════════════════════════════════════
# 工具函数
# ═══════════════════════════════════════════════════════════════════════════

def _term_width() -> int:
    """获取终端宽度，失败时返回默认值 80"""
    try:
        return os.get_terminal_size().columns
    except (OSError, ValueError):
        return 80


def _write(s: str):
    """写入 stdout 并立即刷新"""
    sys.stdout.write(s)
    sys.stdout.flush()


# ═══════════════════════════════════════════════════════════════════════════
# 入口
# ═══════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="NPU & GPU 实时利用率监控 (RK3588 / Orange Pi 5 Plus)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""\
示例:
  %(prog)s              # 每秒刷新
  %(prog)s -i 0.5       # 每 0.5 秒刷新
  %(prog)s -i 2 -n 30   # 每 2 秒刷新, 30 次后退出
  %(prog)s --no-color   # 纯文本输出 (适合重定向/日志)""",
    )
    parser.add_argument("-i", "--interval", type=float, default=1.0,
                        help="刷新间隔 (秒, 默认 1.0)")
    parser.add_argument("-n", "--samples", type=int, default=0,
                        help="采样次数 (0=无限, 默认 0)")
    parser.add_argument("--no-color", action="store_true",
                        help="禁用彩色输出")
    args = parser.parse_args()

    # 检查设备
    gpu_ok = Path("/sys/class/devfreq/fb000000.gpu/load").exists()
    npu_ok = Path("/sys/class/devfreq/fdab0000.npu/load").exists()
    if not gpu_ok:
        print(f"⚠  GPU 设备不可用 (无 /sys/class/devfreq/fb000000.gpu/)")
    if not npu_ok:
        print(f"⚠  NPU 设备不可用 (无 /sys/class/devfreq/fdab0000.npu/)")
    if not gpu_ok and not npu_ok:
        print("没有可监控的设备, 退出。")
        sys.exit(1)

    if args.no_color:
        S.disable_all()

    # 清屏
    _write("\033[2J")

    monitor = Monitor(interval=max(args.interval, 0.1))
    monitor.run(max_samples=args.samples)


if __name__ == "__main__":
    main()
