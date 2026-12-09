from pathlib import Path
from typing import Dict, List

from PIL import Image
from torch.utils.data import Dataset


class FrameDataset(Dataset):
    """从已抽帧的视频文件夹读取图像帧。"""

    SUPPORTED_SUFFIXES = {".jpg", ".jpeg", ".png"}

    def __init__(self, frame_dir: str):
        self.frame_dir = Path(frame_dir)
        if not self.frame_dir.exists():
            raise FileNotFoundError(f"帧文件夹不存在: {self.frame_dir}")
        if not self.frame_dir.is_dir():
            raise NotADirectoryError(f"输入路径不是文件夹: {self.frame_dir}")

        self.image_paths: List[Path] = sorted(
            [
                path
                for path in self.frame_dir.iterdir()
                if path.is_file() and path.suffix.lower() in self.SUPPORTED_SUFFIXES
            ],
            key=lambda p: p.name,
        )
        if not self.image_paths:
            raise ValueError(f"帧文件夹中没有 jpg/jpeg/png 图像: {self.frame_dir}")

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, index: int) -> Dict:
        image_path = self.image_paths[index]
        image = Image.open(image_path).convert("RGB")
        return {
            "frame_id": index,
            "image": image,
            "image_path": str(image_path),
        }
