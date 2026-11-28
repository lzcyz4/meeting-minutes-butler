"""把矢量图标渲染成位图资源（PNG / Windows ICO）。

矢量源就是唯一真相：改图标只改 ``assets/app_icon.svg``，再跑一次本脚本，
``assets/app_icon.png``（512×512，界面用）与 ``assets/app_icon.ico``
（16/24/32/48/64/128/256 多尺寸，任务栏与后续打包用）同时更新。

用法：.venv\\Scripts\\python.exe scripts/build_app_icon.py
"""
from __future__ import annotations

import os
import struct
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QBuffer, QByteArray, QIODevice, Qt
from PySide6.QtGui import QGuiApplication, QImage, QPainter
from PySide6.QtSvg import QSvgRenderer

ROOT = Path(__file__).resolve().parent.parent
SVG_PATH = ROOT / "assets" / "app_icon.svg"
PNG_PATH = ROOT / "assets" / "app_icon.png"
ICO_PATH = ROOT / "assets" / "app_icon.ico"

ICO_SIZES = (16, 24, 32, 48, 64, 128, 256)
PNG_SIZE = 512


def render(renderer: QSvgRenderer, size: int) -> QImage:
    image = QImage(size, size, QImage.Format_ARGB32_Premultiplied)
    image.fill(Qt.transparent)
    painter = QPainter(image)
    painter.setRenderHint(QPainter.Antialiasing, True)
    painter.setRenderHint(QPainter.SmoothPixmapTransform, True)
    renderer.render(painter)
    painter.end()
    return image


def png_bytes(image: QImage) -> bytes:
    data = QByteArray()
    buffer = QBuffer(data)
    buffer.open(QIODevice.WriteOnly)
    image.save(buffer, "PNG")
    buffer.close()
    return bytes(data)


def build_ico(frames: dict[int, bytes]) -> bytes:
    """按 ICO 规范拼装：目录头 + 每条 16 字节目录项 + 各尺寸 PNG 数据。"""
    count = len(frames)
    header = struct.pack("<HHH", 0, 1, count)
    entries, blobs = [], []
    offset = 6 + 16 * count
    for size, blob in frames.items():
        # 256 尺寸在目录里用 0 表示；颜色数 0 = 真彩，planes/bitCount 固定 1/32
        entries.append(struct.pack(
            "<BBBBHHII",
            0 if size >= 256 else size,
            0 if size >= 256 else size,
            0, 0, 1, 32, len(blob), offset,
        ))
        blobs.append(blob)
        offset += len(blob)
    return header + b"".join(entries) + b"".join(blobs)


def main() -> None:
    if not SVG_PATH.exists():
        raise SystemExit(f"缺少矢量源：{SVG_PATH}")
    app = QGuiApplication.instance() or QGuiApplication(sys.argv[:1])  # noqa: F841 - 保证 QPainter 可用
    renderer = QSvgRenderer(str(SVG_PATH))
    if not renderer.isValid():
        raise SystemExit(f"SVG 无法解析：{SVG_PATH}")

    render(renderer, PNG_SIZE).save(str(PNG_PATH), "PNG")
    frames = {size: png_bytes(render(renderer, size)) for size in ICO_SIZES}
    ICO_PATH.write_bytes(build_ico(frames))

    print(f"PNG  {PNG_PATH.relative_to(ROOT)}  {PNG_PATH.stat().st_size} bytes ({PNG_SIZE}px)")
    print(f"ICO  {ICO_PATH.relative_to(ROOT)}  {ICO_PATH.stat().st_size} bytes "
          f"({', '.join(f'{s}px' for s in ICO_SIZES)})")


if __name__ == "__main__":
    main()
