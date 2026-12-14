import os
import re
import zipfile
import numpy as np
import pandas as pd

MAPO_DONGS = {
    "공덕동": 115, "아현동": 110, "도화동": 105, "용강동": 110, "토정동": 100,
    "마포동": 105, "대흥동": 95, "염리동": 105, "노고산동": 88, "신수동": 92,
    "현석동": 98, "구수동": 90, "창전동": 92, "상수동": 95, "하중동": 95,
    "신정동": 90, "당인동": 90, "서교동": 105, "동교동": 102, "합정동": 108,
    "망원동": 85, "연남동": 96, "성산동": 82, "중동": 80, "상암동": 100,
    "신공덕동": 108,
}

DONG_COORDS = {
    "공덕동": (37.5445, 126.9515), "아현동": (37.5540, 126.9565), "도화동": (37.5415, 126.9465),
    "용강동": (37.5410, 126.9410), "토정동": (37.5395, 126.9390), "마포동": (37.5385, 126.9445),
    "대흥동": (37.5495, 126.9430), "염리동": (37.5485, 126.9475), "노고산동": (37.5545, 126.9370),
    "신수동": (37.5475, 126.9345), "현석동": (37.5445, 126.9325), "구수동": (37.5465, 126.9315),
    "창전동": (37.5495, 126.9295), "상수동": (37.5475, 126.9225), "하중동": (37.5450, 126.9275),
    "신정동": (37.5460, 126.9300), "당인동": (37.5440, 126.9185), "서교동": (37.5535, 126.9210),
    "동교동": (37.5585, 126.9245), "합정동": (37.5490, 126.9135), "망원동": (37.5565, 126.9055),
    "연남동": (37.5625, 126.9255), "성산동": (37.5645, 126.9085), "중동": (37.5685, 126.9125),
    "상암동": (37.5785, 126.8915), "신공덕동": (37.5455, 126.9565),
}


class MapoDataProcessor:
    def __init__(self, base_dir: str = "."):
        self.base_dir = base_dir
        zip_path = os.path.join(self.base_dir, "마포구 편의시설.zip")
        extract_dir = os.path.join(self.base_dir, "extracted_data")
        if os.path.exists(zip_path) and not os.path.exists(extract_dir):
            with zipfile.ZipFile(zip_path, "r") as zf:
                zf.extractall(extract_dir)

    def _find_files(self, keyword: str = "", folder_hint=None):
        matched = []
        for root, _, files in os.walk(self.base_dir):
            if folder_hint and folder_hint not in root:
                continue
            for fname in sorted(files):
                if not fname
