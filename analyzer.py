def search_keyword_dongs(self, keyword: str) -> pd.DataFrame:
        q = (keyword or "").strip()
        if not q:
            return pd.DataFrame(columns=["동", "매칭건수", "상세내역"])

        counts = {dong: 0 for dong in MAPO_DONGS}
        details = {dong: [] for dong in MAPO_DONGS}

        def _scan_df(df: pd.DataFrame, label: str, dong_series: pd.Series):
            if df is None or df.empty:
                return
            text_df = df.astype(str)
            mask = pd.Series(False, index=df.index)
            for col in text_df.columns:
                mask = mask | text_df[col].str.contains(q, case=False, na=False)
            matched = df[mask].copy()
            if matched.empty:
                return
            matched["_dong"] = dong_series.reindex(matched.index)
            matched = matched.dropna(subset=["_dong"])
            for dong, grp in matched.groupby("_dong"):
                if dong in counts:
                    counts[dong] += int(len(grp))
                    sample_cols = [
                        c for c in ("사업장명", "시설명", "학교명", "교습과정목록", "단지명", "종목명", "도로명주소", "지번주소", "시설주소")
                        if c in grp.columns
                    ]
                    if sample_cols:
                        sample_vals = (
                            grp[sample_cols[0]]
                            .dropna()
                            .astype(str)
                            .head(2)
                            .tolist()
                        )
                        if sample_vals:
                            details[dong].append(f"{label}: {', '.join(sample_vals)}")
                        else:
                            details[dong].append(f"{label} {len(grp)}건")
                    else:
                        details[dong].append(f"{label} {len(grp)}건")

        try:
            df_store = self._read_table_safe(self._find_first_file("대규모점포"))
            if "영업상태명" in df_store.columns:
                df_store = df_store[df_store["영업상태명"].astype(str).str.contains("영업", na=False)]
            d_store = df_store.get("지번주소", pd.Series(dtype=str)).apply(self.normalize_dong).fillna(
                df_store.get("도로명주소", pd.Series(dtype=str)).apply(self.normalize_dong)
            )
            _scan_df(df_store, "대규모점포", d_store)
        except Exception:
            pass

        try:
            df_acad = self._read_table_safe(self._find_first_file("학원"))
            if "등록상태명" in df_acad.columns:
                df_acad = df_acad[df_acad["등록상태명"] == "개원"]
            d_acad = df_acad.get("도로명상세주소", pd.Series(dtype=str)).apply(self.normalize_dong).fillna(
                df_acad.get("도로명주소", pd.Series(dtype=str)).apply(self.normalize_dong)
            )
            _scan_df(df_acad, "학원교습소", d_acad)
        except Exception:
            pass

        try:
            df_school = self._read_table_safe(self._find_first_file("학교"))
            d_school = df_school.apply(lambda r: self._nearest_dong(r.get("위도"), r.get("경도")), axis=1)
            _scan_df(df_school, "학교", d_school)
        except Exception:
            pass

        try:
            df_park = self._read_table_safe(self._find_first_file("체육시설"))
            dong_col = "동명" if "동명" in df_park.columns else df_park.columns[-1]
            d_park = df_park[dong_col].apply(self.normalize_dong)
            _scan_df(df_park, "공원체육시설", d_park)
        except Exception:
            pass

        try:
            welfare_path = self._find_first_file("사회복지시설")
            rows = []
            with open(welfare_path, encoding="cp949", errors="replace") as f:
                header = f.readline().strip().split(",")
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
            d_welfare = df_welfare[addr_col].apply(self.normalize_dong)
            _scan_df(df_welfare, "사회복지시설", d_welfare)
        except Exception:
            pass

        rows_out = []
        for dong, cnt in counts.items():
            if cnt > 0:
                rows_out.append({
                    "동": dong,
                    "매칭건수": cnt,
                    "상세내역": " / ".join(details[dong][:3]),
                })

        if not rows_out:
            return pd.DataFrame(columns=["동", "매칭건수", "상세내역"])

        out_df = pd.DataFrame(rows_out).sort_values(by=["매칭건수", "동"], ascending=[False, True]).reset_index(drop=True)
        out_df.insert(0, "검색순위", np.arange(1, len(out_df) + 1))
        return out_df
