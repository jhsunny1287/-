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
                if not fname.startswith("~$") and fname.lower().endswith((".csv", ".xlsx", ".xls")):
                    if not keyword or keyword in fname or (folder_hint and folder_hint in root):
                        matched.append(os.path.join(root, fname))
        return matched

    def _read_table(self, path: str, skiprows: int = 0) -> pd.DataFrame:
        if path.lower().endswith((".xlsx", ".xls")):
            return pd.read_excel(path, skiprows=skiprows)
        for enc in ("cp949", "utf-8-sig", "euc-kr", "utf-8"):
            try:
                return pd.read_csv(path, encoding=enc, skiprows=skiprows)
            except UnicodeDecodeError:
                continue
        return pd.DataFrame()

    @staticmethod
    def _clean_num(s: pd.Series) -> pd.Series:
        cleaned = s.astype(str).str.replace(",", "").str.replace("만원", "").str.strip()
        return pd.to_numeric(cleaned, errors="coerce")

    @staticmethod
    def normalize_dong(text):
        if pd.isna(text):
            return None
        for cand in re.findall(r"([가-힣]+)[0-9]?동", str(text)):
            if cand + "동" in MAPO_DONGS:
                return cand + "동"
        return None

    @staticmethod
    def _nearest_dong(lat, lon):
        if pd.isna(lat) or pd.isna(lon):
            return None
        dongs = list(DONG_COORDS.keys())
        coords = np.array(list(DONG_COORDS.values()), dtype=float)
        target = np.array([float(lat), float(lon)], dtype=float)
        return dongs[int(np.argmin(np.linalg.norm(coords - target, axis=1)))]

    def _load_welfare(self) -> pd.DataFrame:
        files = self._find_files("사회복지시설")
        if not files:
            return pd.DataFrame()
        rows = []
        with open(files[0], encoding="cp949", errors="replace") as f:
            header = f.readline().strip().split(",")
            n = len(header)
            for line in f:
                raw = line.rstrip("\r\n")
                if raw.strip():
                    parts = raw.split(",")
                    if len(parts) > n and n >= 10:
                        ex = len(parts) - n
                        parts = parts[:8] + [",".join(parts[8 : 9 + ex])] + parts[9 + ex :]
                    parts += [""] * max(0, n - len(parts))
                    rows.append(parts[:n])
        return pd.DataFrame(rows, columns=header)

    def _get_datasets(self):
        res = {}
        for key in ("대규모점포", "학원", "학교", "체육시설"):
            files = self._find_files(key)
            res[key] = self._read_table(files[0]) if files else pd.DataFrame()
        res["사회복지시설"] = self._load_welfare()
        return res

    def _extract_dongs(self, key: str, df: pd.DataFrame) -> pd.Series:
        if df.empty:
            return pd.Series(dtype=str)
        if key == "대규모점포":
            s1 = df.get("지번주소", pd.Series(dtype=str)).apply(self.normalize_dong)
            s2 = df.get("도로명주소", pd.Series(dtype=str)).apply(self.normalize_dong)
            return s1.fillna(s2)
        if key == "학원":
            s1 = df.get("도로명상세주소", pd.Series(dtype=str)).apply(self.normalize_dong)
            s2 = df.get("도로명주소", pd.Series(dtype=str)).apply(self.normalize_dong)
            return s1.fillna(s2)
        if key == "학교":
            return df.apply(lambda r: self._nearest_dong(r.get("위도"), r.get("경도")), axis=1)
        if key == "체육시설":
            col = "동명" if "동명" in df.columns else df.columns[-1]
            return df[col].apply(self.normalize_dong)
        col = "시설주소" if "시설주소" in df.columns else df.columns[-1]
        return df[col].apply(self.normalize_dong)

    def search_keyword_dongs(self, keyword: str) -> pd.DataFrame:
        q = (keyword or "").strip()
        if not q:
            return pd.DataFrame(columns=["검색순위", "동", "매칭건수", "상세내역"])
        counts = {d: 0 for d in MAPO_DONGS}
        details = {d: [] for d in MAPO_DONGS}
        labels = {
            "대규모점포": "대규모점포",
            "학원": "학원교습소",
            "학교": "학교",
            "체육시설": "공원체육시설",
            "사회복지시설": "사회복지시설",
        }

        for key, df in self._get_datasets().items():
            if df.empty:
                continue
            if key == "대규모점포" and "영업상태명" in df.columns:
                df = df[df["영업상태명"].astype(str).str.contains("영업", na=False)]
            if key == "학원" and "등록상태명" in df.columns:
                df = df[df["등록상태명"] == "개원"]
            mask = df.astype(str).apply(lambda c: c.str.contains(q, case=False, na=False)).any(axis=1)
            sub = df[mask].copy()
            if sub.empty:
                continue
            sub["_dong"] = self._extract_dongs(key, sub)
            for dong, grp in sub.dropna(subset=["_dong"]).groupby("_dong"):
                if dong in counts:
                    counts[dong] += len(grp)
                    scols = [
                        c for c in ("사업장명", "시설명", "학교명", "교습과정목록", "종목명", "도로명주소")
                        if c in grp.columns
                    ]
                    sample = ", ".join(grp[scols[0]].dropna().astype(str).head(2)) if scols else f"{len(grp)}건"
                    details[dong].append(f"{labels[key]}: {sample}")

        rows = [
            {"동": d, "매칭건수": c, "상세내역": " / ".join(details[d][:3])}
            for d, c in counts.items()
            if c > 0
        ]
        if not rows:
            return pd.DataFrame(columns=["검색순위", "동", "매칭건수", "상세내역"])
        out = pd.DataFrame(rows).sort_values(["매칭건수", "동"], ascending=[False, True]).reset_index(drop=True)
        out.insert(0, "검색순위", np.arange(1, len(out) + 1))
        return out

    def _agg_re(self, folder: str, kws: tuple, out_col: str) -> pd.Series:
        frames = []
        for f in self._find_files(folder_hint=folder):
            df = pd.DataFrame()
            for skip in (0, 12, 13, 14, 15, 16, 17):
                tmp = self._read_table(f, skip)
                if any(k in " ".join(map(str, tmp.columns)) for k in ("시군구", "법정동", "거래금액", "보증금", "월세")):
                    df = tmp
                    break
            if df.empty:
                continue
            dcol = next((c for c in df.columns if any(k in str(c) for k in ("법정동", "행정동", "동명", "시군구"))), None)
            vcol = next((c for c in df.columns if any(k in str(c) for k in kws)), None)
            if dcol and vcol:
                df["동"] = df[dcol].apply(self.normalize_dong)
                df["금액"] = self._clean_num(df[vcol])
                sub = df.dropna(subset=["동", "금액"])
                if not sub.empty:
                    frames.append(sub[["동", "금액"]])
        if not frames:
            return pd.Series(dtype=float, name=out_col)
        return pd.concat(frames).groupby("동")["금액"].median().round(0).rename(out_col)

    def _load_pop(self) -> pd.Series:
        files = self._find_files("동별인구")
        if not files:
            return pd.Series(dtype=float, name="인구수")
        df = self._read_table(files[0])
        dcol = next((c for c in df.columns if "동" in str(c) and "코드" not in str(c)), df.columns[0])
        pcol = next((c for c in df.columns if any(k in str(c) for k in ("계", "총인구", "인구수", "합계"))), df.columns[-1])
        df["동"] = df[dcol].apply(self.normalize_dong)
        df["인구수"] = self._clean_num(df[pcol])
        sub = df.dropna(subset=["동", "인구수"])
        if sub.empty:
            return pd.Series(dtype=float, name="인구수")
        return sub.groupby("동")["인구수"].max().rename("인구수")

    def load_and_aggregate(self) -> pd.DataFrame:
        ds = self._get_datasets()
        df = pd.DataFrame({
            "동": list(MAPO_DONGS.keys()),
            "기준월주거비(만원)": list(MAPO_DONGS.values()),
        })
        col_map = {
            "대규모점포": "대규모점포",
            "학원": "학원교습소",
            "학교": "학교",
            "체육시설": "공원체육시설",
            "사회복지시설": "사회복지시설",
        }

        for key, cname in col_map.items():
            sub = ds[key]
            if key == "대규모점포" and "영업상태명" in sub.columns:
                sub = sub[sub["영업상태명"].astype(str).str.contains("영업", na=False)]
            if key == "학원" and "등록상태명" in sub.columns:
                sub = sub[sub["등록상태명"] == "개원"]
            d_s = self._extract_dongs(key, sub)
            cnt = d_s.dropna().value_counts().rename(cname)
            df = df.merge(cnt, left_on="동", right_index=True, how="left")

        df[list(col_map.values())] = df[list(col_map.values())].fillna(0).astype(int)
        df["교육인프라(환산)"] = df["학교"] * 15 + df["학원교습소"]

        extras = [
            self._agg_re("아파트 매매가", ("거래금액", "매매가"), "아파트매매중위(만원)"),
            self._agg_re("아파트 전월세", ("보증금", "전세", "월세"), "아파트전월세기준(만원)"),
            self._agg_re("연립.다세대 매매가", ("거래금액", "매매가"), "연립다세대매매중위(만원)"),
            self._agg_re("연립.다세대 전월세", ("보증금", "전세", "월세"), "연립다세대전월세기준(만원)"),
            self._load_pop(),
        ]
        for s in extras:
            if not s.empty:
                df = df.merge(s, on="동", how="left")
        return df


class QualityOfLifeAnalyzer:
    def __init__(self, df: pd.DataFrame):
        self.norm_df = self._normalize(df)

    @staticmethod
    def _minmax(arr: np.ndarray) -> np.ndarray:
        v = ~np.isnan(arr)
        if not np.any(v) or np.nanmax(arr) == np.nanmin(arr):
            return np.full_like(arr, 50.0, dtype=float)
        scaled = ((arr - np.nanmin(arr)) / (np.nanmax(arr) - np.nanmin(arr))) * 100.0
        return np.round(np.where(v, scaled, 50.0), 1)

    @classmethod
    def _normalize(cls, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        pairs = [
            ("쇼핑점수", "대규모점포"),
            ("교육점수", "교육인프라(환산)"),
            ("여가점수", "공원체육시설"),
            ("복지점수", "사회복지시설"),
        ]
        for dst, src in pairs:
            out[dst] = cls._minmax(out[src].to_numpy(dtype=float))

        raw_sum = (
            out["대규모점포"] * 10
            + out["교육인프라(환산)"]
            + out["공원체육시설"] * 5
            + out["사회복지시설"] * 5
        )
        if "인구수" in out.columns and out["인구수"].notna().any():
            pop = out["인구수"].to_numpy(dtype=float)
            out["인구대비인프라점수"] = cls._minmax(np.where(pop > 0, (raw_sum / pop) * 1000.0, np.nan))
        else:
            out["인구대비인프라점수"] = 50.0

        cands = [
            out[c].to_numpy(dtype=float)
            for c in ("아파트전월세기준(만원)", "연립다세대전월세기준(만원)")
            if c in out.columns and out[c].notna().any()
        ]
        base = out["기준월주거비(만원)"].to_numpy(dtype=float)
        if cands:
            med = np.nanmedian(np.vstack(cands), axis=0)
            est = np.where(~np.isnan(med), np.clip(med * 0.004, 50.0, 200.0), base)
            out["실거래반영주거비(만원)"] = np.round(base * 0.6 + est * 0.4, 1)
        else:
            out["실거래반영주거비(만원)"] = base
        return out

    def evaluate(
        self,
        weights: dict,
        max_budget: float,
        pop_weight: float = 0.2,
        real_estate_blend: float = 0.4,
    ) -> pd.DataFrame:
        w_sum = sum(weights.values())
        if max_budget <= 0 or w_sum <= 0:
            raise ValueError("예산과 가중치 합계는 0보다 커야 합니다.")
        w = {k: v / w_sum for k, v in weights.items()}
        df = self.norm_df.copy()

        base_infra = (
            df["쇼핑점수"] * w["쇼핑"]
            + df["교육점수"] * w["교육"]
            + df["여가점수"] * w["여가"]
            + df["복지점수"] * w["복지"]
        )
        pw = float(np.clip(pop_weight, 0.0, 1.0))
        df["인프라종합점수"] = np.round(base_infra * (1.0 - pw) + df["인구대비인프라점수"] * pw, 1)

        rb = float(np.clip(real_estate_blend, 0.0, 1.0))
        eff_rent = np.round(df["기준월주거비(만원)"] * (1.0 - rb) + df["실거래반영주거비(만원)"] * rb, 1)
        df["적용주거비(만원)"] = eff_rent
        df["예산충족"] = np.where(eff_rent <= max_budget, "예산 내", "예산 초과")
        penalty = np.where(eff_rent <= max_budget, 1.0, 0.75)
        df["가성비지수"] = np.round((df["인프라종합점수"] / np.maximum(eff_rent, 1.0)) * 100 * penalty, 1)

        df = df.sort_values(by=["가성비지수", "인프라종합점수"], ascending=False).reset_index(drop=True)
        df.insert(0, "순위", np.arange(1, len(df) + 1))
        return df
