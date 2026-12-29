"""下位机层：协议、链路抽象、串口实现与 Mock。"""

from oresorter.mcu.link import (
    Ack,
    EjectItem,
    LinkEvent,
    McuDisconnected,
    McuError,
    McuLink,
    McuNack,
    McuStatus,
    McuTimeout,
    SerialMcuLink,
    SerialTransport,
)
from oresorter.mcu.mainboard import MainboardLink
from oresorter.mcu.mock import MockMcuLink, MockMcuServer

__all__ = [
    "Ack",
    "EjectItem",
    "LinkEvent",
    "MainboardLink",
    "McuDisconnected",
    "McuError",
    "McuLink",
    "McuNack",
    "McuStatus",
    "McuTimeout",
    "MockMcuLink",
    "MockMcuServer",
    "SerialMcuLink",
    "SerialTransport",
    "build_mcu_link",
]


def build_mcu_link(cfg):
    """按 ``cfg.system.mcu_kind`` 构造链路（mock / serial）。

    串口对面是整机主控板（``mcu_profile = "mainboard"``）时用 ``MainboardLink``：主控板用的是它自己的
    16 字节定长帧（docs/07），不是阀板的 v0.2 帧。
    """
    if cfg.system.mcu_kind == "mock":
        return MockMcuLink(cfg)
    if cfg.system.mcu_kind == "serial":
        if cfg.system.mcu_profile == "mainboard":
            return MainboardLink(cfg)
        return SerialMcuLink(cfg)
    raise McuError(f"未知下位机链路类型: {cfg.system.mcu_kind}")
