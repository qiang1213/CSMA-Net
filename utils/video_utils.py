from pathlib import Path
from typing import Iterable


def ensure_dir(path: str) -> Path:
    """确保目录存在，并返回 Path 对象。"""
    directory = Path(path)
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def is_image_file(path: str, suffixes: Iterable[str] = (".jpg", ".jpeg", ".png")) -> bool:
    """判断路径是否为支持的图像文件。"""
    return Path(path).suffix.lower() in set(suffixes)
