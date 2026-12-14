with c2:
        st.markdown("#### 마포구 동별 가성비 분포 지도")
        map_df = view_df.dropna(subset=["lat", "lon"]).copy()
        if map_df.empty:
            st.info("표시할 좌표 데이터가 없습니다.")
        else:
            map_df["마커크기"] = map_df["가성비지수"].clip(lower=10.0)
            fig_map = px.scatter_map(
                map_df,
                lat="lat",
                lon="lon",
                size="마커크기",
                size_max=28,
                color="예산충족",
                hover_name="동",
                hover_data={
                    "적용주거비(만원)": True,
                    "기준월주거비(만원)": True,
                    "인프라종합점수": True,
                    "가성비지수": True,
                    "마커크기": False,
                    "lat": False,
                    "lon": False,
                },
                color_discrete_map={"예산 내": "#2563EB", "예산 초과": "#EF4444"},
                center={"lat": 37.5545, "lon": 126.9250},
                zoom=11.8,
                height=420,
            )
            fig_map.update_layout(
                map_style="open-street-map",
                margin=dict(l=0, r=0, t=10, b=0),
            )
            st.plotly_chart(fig_map, width="stretch")
