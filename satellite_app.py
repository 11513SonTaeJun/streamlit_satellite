import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import joblib
import os

# 1. 페이지 기본 설정 및 모던 다크 테마 디자인
st.set_page_config(
    page_title="현대 인공위성 종류 분석 앱",
    page_icon="🛰️",
    layout="wide"
)

# 모던 무채색 기반 UI 디자인 (보라, 푸른, 주황 포인트)
st.markdown("""
    <style>
    /* 전체 배경 및 기본 텍스트 색상 */
    .stApp {
        background-color: #121214;
        color: #E2E8F0;
    }
    /* 제목 스타일 (보라색 포인트) */
    h1 {
        color: #A855F7 !important;
        font-family: 'Helvetica Neue', sans-serif;
        font-weight: 700;
    }
    /* 서브제목 스타일 (푸른색 포인트) */
    h2, h3, h4 {
        color: #3B82F6 !important;
        font-weight: 600;
    }
    /* 셀렉트박스 등 라벨 스타일 (주황색 포인트) */
    label {
        color: #F97316 !important;
        font-weight: 600 !important;
    }
    /* 구분선 스타일 */
    hr {
        border-color: #2D3748 !important;
    }
    </style>
""", unsafe_allow_html=True)

# 2. 데이터 및 머신러닝 리소스 로드
@st.cache_resource
def load_resources():
    csv_path = "satellite.csv"
    model_path = "satellite_model.pkl"
    scaler_path = "satellite_scaler.pkl"
    
    if not (os.path.exists(csv_path) and os.path.exists(model_path) and os.path.exists(scaler_path)):
        return None, None, None

    df = pd.read_csv(csv_path)
    model = joblib.load(model_path)
    scaler = joblib.load(scaler_path)
    
    # [코랩 전처리 재현] 결측치 및 이상치 필터링
    df_clean = df.dropna(subset=['object_type']).copy()
    df_clean = df_clean[df_clean['altitude_km'] <= 50000]
    df_clean = df_clean[df_clean['object_type'] == 'PAYLOAD'].copy()
    
    # 앱 디스플레이용 원본 컬럼 백업 보존 및 이름 변경
    df_clean = df_clean.rename(columns={
        'name': 'name',
        'altitude_km': '고도',
        'satellite_constellation': '원래종류',
        'inclination': '경사각'
    })
    
    # 코랩 학습과 완전히 일치하는 컬럼명으로 변수셋 준비
    mapping = {'Other': 0, 'Glonass': 1, 'Beidou': 2, 'Galileo': 3, 'OneWeb': 4, 'Starlink Gen 1': 5}
    df_clean['군집여부'] = df_clean['원래종류'].map(mapping)
    
    # 모델 예측용 기능 공간 분리 (컬럼명 순서 일치: 고도, 군집여부, 경사각)
    X = df_clean[['고도', '군집여부', '경사각']]
    
    # 스케일링 후 예측 수행
    X_scaled = scaler.transform(X)
    df_clean['cluster_4'] = model.predict(X_scaled)
    
    return df_clean, model, scaler

df_app, model_4, scaler = load_resources()

if df_app is None:
    st.error("⚠️ `satellite.csv`, `satellite_model.pkl`, `satellite_scaler.pkl` 파일이 현재 스크립트(`app.py`)와 동일한 폴더에 있는지 확인해주세요.")
    st.stop()

# 3. 메인 헤더 레이아웃
st.title("🛰️ 현대 인공위성 종류 분석 및 시각화 시스템")
st.write("K-Means 군집 분석 모델 기반 궤도 데이터 탐색 웹 애플리케이션")
st.write("---")

# 4. 사용자가 요청한 대분류 폴더 리스트 구조화
st.subheader("📂 인공위성 종류별 폴더 선택")

folder_options = ['Other (독립위성)', 'Glonass (글로나스)', 'Beidou (베이두)', 'Galileo (갈릴레오)', 'Starlink Gen 1 (스타링크)']
folder_mapping = {
    'Other (독립위성)': 'Other',
    'Glonass (글로나스)': 'Glonass',
    'Beidou (베이두)': 'Beidou',
    'Galileo (갈릴레오)': 'Galileo',
    'Starlink Gen 1 (스타링크)': 'Starlink Gen 1'
}

selected_folder = st.selectbox("조회할 위성 그룹 폴더를 열어주세요:", folder_options)
target_constellation = folder_mapping[selected_folder]

# 선택한 폴더에 맞게 데이터 필터링
filtered_df = df_app[df_app['원래종류'] == target_constellation]

if filtered_df.empty:
    st.warning(f"선택하신 '{selected_folder}' 폴더 내에 일치하는 PAYLOAD 위성 데이터가 존재하지 않습니다.")
else:
    # 5. 폴더 내 위성 목록 리스트 선택 UI
    satellite_list = filtered_df['name'].unique()
    selected_satellite = st.selectbox(f"📄 {selected_folder} 내부 위성 목록 ({len(satellite_list)}개 선택 가능):", satellite_list)
    
    # 선택된 개별 위성 상세 데이터 추출
    sat_info = filtered_df[filtered_df['name'] == selected_satellite].iloc[0]
    st.write("---")
    
    # 6. 화면 분할 (좌측: 군집 기반 정보 / 우측: 실시간 위치 플롯 시각화)
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.markdown(f"### 🔍 위성 상세 제원: **{selected_satellite}**")
        st.write(f"**📡 소속 폴더:** {selected_folder}")
        st.write(f"**📈 현재 궤도 고도:** {sat_info['고도']:.2f} km")
        st.write(f"**📐 궤도 경사각:** {sat_info['경사각']:.4f}°")
        st.write(f"**🤖 AI 모델 할당 군집 코드:** `{sat_info['cluster_4']}`번 군집")
        
        st.markdown("<br><h4>💡 분석 모델 기반 특징 해석</h4>", unsafe_allow_html=True)
        cluster_id = sat_info['cluster_4']
        
        if cluster_id == 0:
            st.info("**[저고도 고위도 위성 (스타링크 극궤도 망 등)]**\n\n저고도에서 높은 위도를 통과하는 극궤도 성향의 위성군입니다. 지상망 설치가 까다로운 고위도 및 음영 지역에 촘촘한 밀도의 위성 통신 서비스를 제공하는 특성을 가집니다.")
        elif cluster_id == 1:
            st.success("**[고고도 저위도 위성]**\n\n매우 높은 고도 궤도를 가지며 적도면에 가까운 경사각을 유지합니다. 적은 수의 기기로 지구 전반을 포괄할 수 있어 대륙간 지상파 방송 송출, 장거리 통신, 광역 기상 관측용으로 활용됩니다.")
        elif cluster_id == 2:
            st.warning("**[중저고도 중고위도 위성 (독립위성 등)]**\n\n주로 저지구궤도(LEO) 영역 내에서 국가 및 연구기관의 고유 목적에 맞춰 지구 표면 관측, 정밀 과학 지형 연구, 독자적인 군사/해양 탐사 임무를 독립적으로 수행합니다.")
        elif cluster_id == 3:
            st.error("**[초저고도 중위도 위성 (스타링크 주 통신망 등)]**\n\n매우 낮은 고도 궤도 위에서 인구 밀집 지역인 중위도 권역을 집중 순회하는 위성군입니다. 대다수가 초고속 데이터 통신 위성으로 구성되어 저지연 대용량 초네트워크 환경을 구축합니다.")

    with col2:
        st.markdown("### 📊 고도 및 경사각 분포 그래프 내 위치")
        
        # 무채색 모던 테마에 맞춘 컬러 맵 생성 (보라, 주황, 푸른색, 회색)
        cluster_colors = {0: '#A855F7', 1: '#F97316', 2: '#3B82F6', 3: '#64748B'}
        
        # Plotly 그리기용 데이터 정렬 및 문자열 군집 라벨 추가
        df_plot = df_app.copy()
        df_plot['군집'] = df_plot['cluster_4'].apply(lambda x: f"군집 {x}")
        
        # 1) 전체 데이터 산점도 베이스 구축
        fig = px.scatter(
            df_plot, 
            x='고도', 
            y='경사각', 
            color='cluster_4',
            color_continuous_scale=[[0, '#A855F7'], [0.33, '#F97316'], [0.66, '#3B82F6'], [1.0, '#64748B']],
            opacity=0.4,
            hover_data={'name': True, '고도': ':.2f', '경사각': ':.4f', 'cluster_4': False}
        )
        
        # 컬러바 제거하고 범례 형태로 고정하기 위한 트릭 및 마커 사이즈 조절
        fig.update_traces(marker=dict(size=5), showlegend=False)
        fig.update_coloraxes(showscale=False)
        
        # 범례 수동 생성을 위한 군집별 trace 추가
        for c_id, color in cluster_colors.items():
            fig.add_trace(
                go.Scatter(
                    x=[None], y=[None],
                    mode='markers',
                    marker=dict(size=7, color=color),
                    name=f"군집 {c_id}"
                )
            )

        # 2) 선택된 현재 위성 위치를 커다란 빨간색 외곽선의 흰색 'X' 마커로 오버레이
        fig.add_trace(
            go.Scatter(
                x=[sat_info['고도']],
                y=[sat_info['경사각']],
                mode='markers',
                marker=dict(
                    symbol='x',
                    size=15,
                    color='#FFFFFF',
                    line=dict(width=2, color='#EF4444')
                ),
                name='선택된 위성 위치',
                hovertemplate=f"<b>{selected_satellite}</b><br>고도: {sat_info['고도']:.2f} km<br>경사각: {sat_info['경사각']:.4f}°<extra></extra>"
            )
        )
        
        # 3) [★에러 해결 부분] 올바른 구조의 무채색 모던 웹 레이아웃 디자인 적용
        fig.update_layout(
            title=dict(
                text=f"[{selected_satellite}] 위치 분석 플롯",
                font=dict(color='#A855F7', size=16)
            ),
            xaxis=dict(
                title=dict(
                    text="고도 (km)",
                    font=dict(color='#94A3B8', size=12) # title font 올바른 경로 수정
                ),
                gridcolor='rgba(255,255,255,0.07)',
                tickfont=dict(color='#94A3B8', size=10)
            ),
            yaxis=dict(
                title=dict(
                    text="경사각 (degrees)",
                    font=dict(color='#94A3B8', size=12) # title font 올바른 경로 수정
                ),
                gridcolor='rgba(255,255,255,0.07)',
                tickfont=dict(color='#94A3B8', size=10)
            ),
            paper_bgcolor='#121214',  # 웹앱 외부 배경과 통일
            plot_bgcolor='#1E1E24',   # 그래프 내부 무채색 다크 테마
            legend=dict(
                font=dict(color='#E2E8F0', size=10),
                bgcolor='rgba(30,30,36,0.8)',
                bordercolor='rgba(0,0,0,0)'
            ),
            margin=dict(l=40, r=40, t=50, b=40),
            height=450
        )
        
        # streamlit에 플롯 출력
        st.plotly_chart(fig, use_container_width=True)