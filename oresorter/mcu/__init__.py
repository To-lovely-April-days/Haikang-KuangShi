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
from oresorter.mcu.mock import MockMcuLink, MockMcuServer

__all__ = [
    "Ack",
    "EjectItem",
    "LinkEvent",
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
    """按 ``cfg.system.mcu_kind`` 构造链路（mock / serial）。"""
    if cfg.system.mcu_kind == "mock":
        return MockMcuLink(cfg)
    if cfg.system.mcu_kind == "serial":
        return SerialMcuLink(cfg)
    raise McuError(f"未知下位机链路类型: {cfg.system.mcu_kind}")
