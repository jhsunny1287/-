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
        self._prepare_dir()

    def _prepare_dir(self):
        zip_path = os.path.join(self.base_dir, "마포구 편의시설.zip")
        extract_dir = os.path.join(self.base_dir, "extracted_data")
        if os.path.exists(zip_path) and not os.path.exists(extract_dir):
            with zipfile.ZipFile(zip_path, "r") as zf:
                zf.extractall(extract_dir)

    def _find_files(self, keyword: str = "", folder_hint=None, exts=(".csv", ".xlsx", ".xls")):
        matched = []
        for root, _, files in os.walk(self.base_dir):
            if folder_hint and folder_hint not in root:
                continue
            for fname in sorted(files):
                if fname.startswith("~$"):
                    continue
                low = fname.lower()
                if low.endswith(exts) and (not keyword or keyword in fname or (folder_hint and folder_hint in root)):
                    matched.append(os.path.join(root, fname))
        return matched

    def _find_first_file(self, keyword: str, folder_hint=None) -> str:
        files = self._find_files(keyword=keyword, folder_hint=folder_hint)
        if not files:
            raise FileNotFoundError(f"'{keyword}' 관련 파일을 찾을 수 없습니다.")
        return files[0]

    def _read_table_safe(self, path: str, skiprows: int = 0) -> pd.DataFrame:
        ext = os.path.splitext(path)[1].lower()
        if ext in (".xlsx", ".xls"):
            return pd.read_excel(path, skiprows=skiprows)
        for enc in ("cp949", "utf-8-sig", "euc-kr", "utf-8"):
            try:
                return pd.read_csv(path, encoding=enc, skiprows=skiprows)
            except UnicodeDecodeError:
                continue
        raise ValueError(f"인코딩을 읽을 수 없습니다: {path}")

    def _read_real_estate_file(self, path: str) -> pd.DataFrame:
        for skip in (0, 12, 13, 14, 15, 16, 17):
            try:
                df = self._read_table_safe(path, skiprows=skip)
                cols_str = " ".join(str(c) for c in df.columns)
                if any(k in cols_str for k in ("시군구", "법정동", "거래금액", "보증금", "월세", "단지명")):
                    return df
            except Exception:
                continue
        return self._read_table_safe(path, skiprows=0)

    @staticmethod
    def _clean_number(series: pd.Series) -> pd.Series:
        cleaned = (
            series.astype(str)
            .str.replace(",", "", regex=False)
            .str.replace("만원", "", regex=False)
            .str.strip()
        )
        return pd.to_numeric(cleaned, errors="coerce")

    @staticmethod
    def normalize_dong(text):
        if pd.isna(text):
            return None
        for cand in re.findall(r"([가-힣]+)[0-9]?동", str(text)):
            dong = cand + "동"
            if dong in MAPO_DONGS:
                return dong
        return None

    @staticmethod
    def _nearest_dong(lat, lon):
        if pd.isna(lat) or pd.isna(lon):
            return None
        dongs = list(DONG_COORDS.keys())
        coords = np.array(list(DONG_COORDS.values()), dtype=float)
        target = np.array([float(lat), float(lon)], dtype=float)
        return dongs[int(np.argmin(np.linalg.norm(coords - target, axis=1)))]

    def _aggregate_real_estate(self, folder_hint: str, value_keywords: tuple, out_col: str) -> pd.Series:
        files = self._find_files(keyword="", folder_hint=folder_hint)
        if not files:
            return pd.Series(dtype=float, name=out_col)

        frames = []
        for fpath in files:
            df = self._read_real_estate_file(fpath)
            dong_col = next((c for c in df.columns if any(k in str(c) for k in ("법정동", "행정동", "동명", "시군구", "주소"))), None)
            if dong_col is None:
                continue
            df["동"] = df[dong_col].apply(self.normalize_dong)

            val_col = next((c for c in df.columns if any(k in str(c) for k in value_keywords)), None)
            if val_col is None:
                continue
            df["금액"] = self._clean_number(df[val_col])
            sub = df.dropna(subset=["동", "금액"])
            if not sub.empty:
                frames.append(sub[["동", "금액"]])

        if not frames:
            return pd.Series(dtype=float, name=out_col)

        merged = pd.concat(frames, ignore_index=True)
        return merged.groupby("동")["금액"].median().round(0).rename(out_col)

    def _load_population(self) -> pd.Series:
        files = self._find_files(keyword="동별인구")
        if not files:
            return pd.Series(dtype=float, name="인구수")

        df = self._read_table_safe(files[0])
        dong_col = next((c for c in df.columns if "동" in str(c) and "코드" not in str(c)), df.columns[0])
        pop_col = next(
            (c for c in df.columns if any(k in str(c) for k in ("계", "총인구", "인구수", "합계"))),
            df.columns[1] if len(df.columns) > 1 else df.columns[0],
        )
        df["동"] = df[dong_col].apply(self.normalize_dong)
        df["인구수"] = self._clean_number(df[pop_col])
        sub = df.dropna(subset=["동", "인구수"])
        if sub.empty:
            return pd.Series(dtype=float, name="인구수")
        return sub.groupby("동")["인구수"].max().rename("인구수")

    def load_and_aggregate(self) -> pd.DataFrame:
        df_store = self._read_table_safe(self._find_first_file("대규모점포"))
        if "영업상태명" in df_store.columns:
            df_store = df_store[df_store["영업상태명"].astype(str).str.contains("영업", na=False)]
        df_store["동"] = df_store.get("지번주소", pd.Series(dtype=str)).apply(self.normalize_dong).fillna(
            df_store.get("도로명주소", pd.Series(dtype=str)).apply(self.normalize_dong)
        )
        s_store = df_store.dropna(subset=["동"]).groupby("동").size().rename("대규모점포")

        df_acad = self._read_table_safe(self._find_first_file("학원"))
        if "등록상태명" in df_acad.columns:
            df_acad = df_acad[df_acad["등록상태명"] == "개원"]
        df_acad["동"] = df_acad.get("도로명상세주소", pd.Series(dtype=str)).apply(self.normalize_dong).fillna(
            df_acad.get("도로명주소", pd.Series(dtype=str)).apply(self.normalize_dong)
        )
        s_acad = df_acad.dropna(subset=["동"]).groupby("동").size().rename("학원교습소")

        df_school = self._read_table_safe(self._find_first_file("학교"))
        df_school["동"] = df_school.apply(lambda r: self._nearest_dong(r.get("위도"), r.get("경도")), axis=1)
        s_school = df_school.dropna(subset=["동"]).groupby("동").size().rename("학교")

        df_park = self._read_table_safe(self._find_first_file("체육시설"))
        dong_col = "동명" if "동명" in df_park.columns else df_park.columns[-1]
        df_park["동"] = df_park[dong_col].apply(self.normalize_dong)
        s_park = df_park.dropna(subset=["동"]).groupby("동").size().rename("공원체육시설")

        welfare_path = self._find_first_file("사회복지시설")
        rows = []
        with open(welfare_path, encoding="cp949", errors="replace") as f:
            header_line = f.readline().strip()
            header = header_line.split(",")
            col_len = len(header)
            for line in f:
                raw = line.rstrip("\r\n")
                if not raw.strip():
                    continue
                parts = raw.split(",")
                if len(parts) > col_len and col_len >= 10:
                    extra = len(parts) - col_len
                    parts = parts[:8] + [",".join(parts[8 : 9 + extra])] + parts[9 + extra :]
                if len(parts) < col_len:
                    parts += [""] * (col_len - len(parts))
                rows.append(parts[:col_len])
        df_welfare = pd.DataFrame(rows, columns=header)
        addr_col = "시설주소" if "시설주소" in df_welfare.columns else header[-1]
        df_welfare["동"] = df_welfare[addr_col].apply(self.normalize_dong)
        s_welfare = df_welfare.dropna(subset=["동"]).groupby("동").size().rename("사회복지시설")

        s_apt_sale = self._aggregate_real_estate("아파트 매매가", ("거래금액", "매매가"), "아파트매매중위(만원)")
        s_apt_rent = self._aggregate_real_estate("아파트 전월세", ("보증금", "전세", "월세"), "아파트전월세기준(만원)")
        s_vil_sale = self._aggregate_real_estate("연립.다세대 매매가", ("거래금액", "매매가"), "연립다세대매매중위(만원)")
        s_vil_rent = self._aggregate_real_estate("연립.다세대 전월세", ("보증금", "전세", "월세"), "연립다세대전월세기준(만원)")
        s_pop = self._load_population()

        df = pd.DataFrame({"동": list(MAPO_DONGS.keys())})
        df["기준월주거비(만원)"] = df["동"].map(MAPO_DONGS)
        for s in (s_store, s_acad, s_school, s_park, s_welfare):
            df = df.merge(s, on="동", how="left")

        cols = ["대규모점포", "학원교습소", "학교", "공원체육시설", "사회복지시설"]
        df[cols] = df[cols].fillna(0).astype(int)
        df["교육인프라(환산)"] = df["학교"] * 15 + df["학원교습소"]

        for extra_s in (s_apt_sale, s_apt_rent, s_vil_sale, s_vil_rent, s_pop):
            if not extra_s.empty:
                df = df.merge(extra_s, on="동", how="left")

        return df


class QualityOfLifeAnalyzer:
    def __init__(self, df: pd.DataFrame):
        self.norm_df = self._normalize(df)

    @staticmethod
    def _minmax_100(arr: np.ndarray) -> np.ndarray:
        valid = ~np.isnan(arr)
        if not np.any(valid):
            return np.full_like(arr, 50.0, dtype=float)
        mn = np.nanmin(arr)
        mx = np.nanmax(arr)
        if mx - mn == 0:
            return np.full_like(arr, 50.0, dtype=float)
        scaled = ((arr - mn) / (mx - mn)) * 100.0
        return np.round(np.where(valid, scaled, 50.0), 1)

    @classmethod
    def _normalize(cls, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        pairs = {
            "쇼핑점수": "대규모점포",
            "교육점수": "교육인프라(환산)",
            "여가점수": "공원체육시설",
            "복지점수": "사회복지시설",
        }
        for dst, src in pairs.items():
            arr = out[src].to_numpy(dtype=float)
            out[dst] = cls._minmax_100(arr)

        raw_infra_sum = (
            out["대규모점포"].to_numpy(dtype=float) * 10
            + out["교육인프라(환산)"].to_numpy(dtype=float)
            + out["공원체육시설"].to_numpy(dtype=float) * 5
            + out["사회복지시설"].to_numpy(dtype=float) * 5
        )
        if "인구수" in out.columns and out["인구수"].notna().any():
            pop = out["인구수"].to_numpy(dtype=float)
            per_1k = np.where((~np.isnan(pop)) & (pop > 0), (raw_infra_sum / pop) * 1000.0, np.nan)
            out["인구대비인프라점수"] = cls._minmax_100(per_1k)
        else:
            out["인구대비인프라점수"] = 50.0

        rent_candidates = []
        for col in ("아파트전월세기준(만원)", "연립다세대전월세기준(만원)"):
            if col in out.columns and out[col].notna().any():
                rent_candidates.append(out[col].to_numpy(dtype=float))

        base_rent = out["기준월주거비(만원)"].to_numpy(dtype=float)
        if rent_candidates:
            stacked = np.vstack(rent_candidates)
            with np.errstate(all="ignore"):
                med_deposit = np.nanmedian(stacked, axis=0)
            est_rent = np.where(~np.isnan(med_deposit), np.clip(med_deposit * 0.004, 50.0, 200.0), base_rent)
            out["실거래반영주거비(만원)"] = np.round(base_rent * 0.6 + est_rent * 0.4, 1)
        else:
            out["실거래반영주거비(만원)"] = base_rent.astype(float)

        return out

    def evaluate(
        self,
        weights: dict,
        max_budget: float,
        pop_weight: float = 0.2,
        real_estate_blend: float = 0.4,
    ) -> pd.DataFrame:
        if max_budget <= 0 or sum(weights.values()) <= 0:
            raise ValueError("예산과 가중치 합계는 0보다 커야 합니다.")
        w_sum = sum(weights.values())
        w = {k: v / w_sum for k, v in weights.items()}
        df = self.norm_df.copy()

        base_infra = (
            df["쇼핑점수"].to_numpy() * w["쇼핑"]
            + df["교육점수"].to_numpy() * w["교육"]
            + df["여가점수"].to_numpy() * w["여가"]
            + df["복지점수"].to_numpy() * w["복지"]
        )

        p_w = float(np.clip(pop_weight, 0.0, 1.0))
        infra = base_infra * (1.0 - p_w) + df["인구대비인프라점수"].to_numpy() * p_w
        df["인프라종합점수"] = np.round(infra, 1)

        base_rent = df["기준월주거비(만원)"].to_numpy(dtype=float)
        re_rent = df["실거래반영주거비(만원)"].to_numpy(dtype=float)
        r_blend = float(np.clip(real_estate_blend, 0.0, 1.0))
        effective_rent = np.round(base_rent * (1.0 - r_blend) + re_rent * r_blend, 1)
        df["적용주거비(만원)"] = effective_rent

        df["예산충족"] = np.where(effective_rent <= max_budget, "예산 내", "예산 초과")
        penalty = np.where(effective_rent <= max_budget, 1.0, 0.75)
        df["가성비지수"] = np.round((df["인프라종합점수"] / np.maximum(effective_rent, 1.0)) * 100 * penalty, 1)

        df = df.sort_values(by=["가성비지수", "인프라종합점수"], ascending=False).reset_index(drop=True)
        df.insert(0, "순위", np.arange(1, len(df) + 1))
        return df
