import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st

# Dashboard dùng đúng bộ dữ liệu đã làm sạch và mô hình RF đã huấn luyện.
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_FILE = os.path.join(BASE_DIR, "smmh_cleaned.csv")
MODEL_FILE = os.path.join(BASE_DIR, "model_rf.pkl")
TARGET = "Target_Sleep"

st.set_page_config(page_title="Social Media & Sleep", page_icon="🌙", layout="wide")

st.markdown(
    """
    <style>
    .block-container {padding-top: 2.4rem; padding-bottom: 3rem; max-width: 1180px;}
    h1 {font-weight: 700; letter-spacing: -0.5px; color: #1F3347;}
    h2, h3 {color: #1F3347; font-weight: 650;}
    [data-testid="stCaptionContainer"] {color: #6B7F93;}
    [data-testid="stMetric"] {
        background: #FFFFFF; border: 1px solid #DCE7F1; border-radius: 14px;
        padding: 16px 20px; box-shadow: 0 1px 3px rgba(31, 51, 71, 0.06);
    }
    [data-testid="stMetricValue"] {color: #2F6191; font-weight: 650;}
    [data-testid="stMetricLabel"] {color: #5E7388;}
    [data-testid="stForm"] {
        background: #FFFFFF; border: 1px solid #DCE7F1; border-radius: 16px; padding: 1.4rem 1.6rem;
    }
    [data-testid="stTabs"] button[role="tab"] {font-size: 1.02rem; padding-bottom: 0.6rem;}
    [data-testid="stFormSubmitButton"] button {
        border-radius: 10px; padding: 0.55rem 1.8rem; font-weight: 600; border: none;
    }
    [data-testid="stAlert"] {border-radius: 12px; border: none;}
    /* Dự phòng khi chưa có .streamlit/config.toml: đổi tông đỏ mặc định sang xanh dịu */
    [data-testid="stApp"] {background: #F6F9FC;}
    [data-testid="stSlider"], [data-testid="stMultiSelect"], [data-testid="stTabs"] [role="tablist"] {
        filter: hue-rotate(215deg) saturate(0.75);
    }
    [data-testid="stFormSubmitButton"] button {background: #3B6A9A; color: #FFFFFF;}
    [data-testid="stFormSubmitButton"] button:hover {background: #2F5A86; color: #FFFFFF;}
    [data-testid="stDataFrame"] {border: 1px solid #DCE7F1; border-radius: 12px; overflow: hidden;}
    </style>
    """,
    unsafe_allow_html=True,
)
CHART_COLOR = "#6FA3CF"

@st.cache_data
def load_data(path):
    return pd.read_csv(path)

@st.cache_resource
def load_model(path):
    return joblib.load(path)

df = load_data(DATA_FILE)
model = load_model(MODEL_FILE)

st.title("Mạng xã hội và nguy cơ mất ngủ")
st.caption("Dashboard khám phá dữ liệu và minh họa dự đoán từ mô hình Random Forest đã huấn luyện.")

tab_eda, tab_predict = st.tabs(["Tổng quan dữ liệu", "Dự đoán nguy cơ"])

with tab_eda:
    st.subheader("Khám phá dữ liệu khảo sát")
    st.write("Sử dụng bộ lọc để xem phân bố mẫu và tỷ lệ nhóm có nguy cơ mất ngủ trong dữ liệu.")
    gender_options = {
        "Nữ": "Gender_Female",
        "Nam": "Gender_Male",
        "Khác": "Gender_Other",
    }
    gender_selected = st.multiselect("Giới tính", list(gender_options.keys()), default=list(gender_options.keys()))
    age_min = int(df["Age"].min())
    age_max = int(df["Age"].max())
    age_range = st.slider("Độ tuổi", age_min, age_max, (age_min, age_max))

    platform_map = {
        "TikTok": "Has_TikTok",
        "Instagram": "Has_Instagram",
        "YouTube": "Has_YouTube",
        "Facebook": "Has_Facebook",
    }
    platform_selected = st.multiselect(
        "Nền tảng mạng xã hội (chọn nền tảng người tham gia có sử dụng)",
        list(platform_map.keys()),
        default=list(platform_map.keys())
    )

    filtered = df[(df["Age"] >= age_range[0]) & (df["Age"] <= age_range[1])]
    gender_mask = pd.Series(False, index=filtered.index)
    for label in gender_selected:
        gender_mask |= filtered[gender_options[label]] == 1
    filtered = filtered[gender_mask]

    # Lọc theo các nền tảng được chọn: giữ người có ít nhất một nền tảng trong lựa chọn.
    if platform_selected:
        cols = [platform_map[p] for p in platform_selected]
        filtered = filtered[filtered[cols].sum(axis=1) > 0]
    else:
        filtered = filtered.iloc[0:0]

    total = len(filtered)
    risk_rate = filtered[TARGET].mean() * 100 if total else 0
    c1, c2, c3 = st.columns(3)
    c1.metric("Số mẫu sau lọc", f"{total:,}")
    c2.metric("Tuổi trung bình", f"{filtered['Age'].mean():.1f}" if total else "—")
    c3.metric("Tỷ lệ Target_Sleep = 1", f"{risk_rate:.1f}%" if total else "—")

    if total:
        left, right = st.columns(2)
        with left:
            st.markdown("**Phân bố nhãn mục tiêu**")
            label_counts = filtered[TARGET].value_counts().sort_index()
            label_counts.index = ["Lớp 0: Bình thường" if x == 0 else "Lớp 1: Nguy cơ cao" for x in label_counts.index]
            st.bar_chart(label_counts, horizontal=True, height=320, color=CHART_COLOR)
        with right:
            st.markdown("**Số mẫu theo độ tuổi**")
            st.bar_chart(filtered["Age"].value_counts().sort_index(), height=320, color=CHART_COLOR)
        st.markdown("**Bảng dữ liệu sau lọc**")
        st.dataframe(filtered, width="stretch", hide_index=True)
    else:
        st.warning("Không có mẫu phù hợp với bộ lọc hiện tại. Hãy mở rộng tuổi, giới tính hoặc chọn nền tảng.")

with tab_predict:
    st.subheader("Nhập thói quen sử dụng mạng xã hội")
    st.info("Công cụ trả về dự đoán của mô hình trên dữ liệu đầu vào. Đây là kết quả mô hình học máy, không phải chẩn đoán y khoa.")
    with st.form("prediction_form"):
        col1, col2 = st.columns(2)
        with col1:
            age = st.number_input("Tuổi", min_value=13, max_value=100, value=21, step=1)
            gender = st.selectbox("Giới tính", ["Nữ", "Nam", "Khác"])
            relationship = st.selectbox("Tình trạng quan hệ", ["Độc thân", "Đang trong mối quan hệ", "Đã kết hôn", "Đã ly hôn"])
            occupation = st.selectbox("Nghề nghiệp", ["Sinh viên đại học", "Học sinh", "Người làm công ăn lương", "Đã nghỉ hưu"])
            use_sm = st.selectbox("Có sử dụng mạng xã hội không?", ["Có", "Không"])
            num_platforms = st.slider("Số nền tảng đang sử dụng", 1, 9, 4)
            avg_time = st.select_slider("Mức thời gian sử dụng MXH trung bình (mã trong dữ liệu 0–5)", options=list(range(6)), value=3)
            platforms = st.multiselect("Nền tảng đang sử dụng", ["TikTok", "Instagram", "YouTube", "Facebook"], default=["Instagram", "YouTube"])
        with col2:
            st.markdown("**Các câu hỏi về trải nghiệm sử dụng MXH**")
            st.caption("Chọn mức 1–5 theo thang mã hóa của bộ dữ liệu (1 = mức thấp, 5 = mức cao).")
            q9 = st.slider("Sử dụng MXH mà không có mục đích cụ thể", 1, 5, 3)
            q10 = st.slider("Bị MXH làm xao nhãng khi bận việc", 1, 5, 3)
            q11 = st.slider("Cảm thấy bồn chồn khi không dùng MXH", 1, 5, 3)
            q12 = st.slider("Dễ bị MXH làm phân tâm", 1, 5, 3)
            q13 = st.slider("Lo lắng về điều đang diễn ra trên MXH", 1, 5, 3)
            q14 = st.slider("Khó tập trung do MXH", 1, 5, 3)
            q15 = st.slider("So sánh thành công của bản thân với người khác", 1, 5, 3)
            q16 = st.slider("Cảm xúc khi so sánh bản thân trên MXH", 1, 5, 3)
            q17 = st.slider("Tìm kiếm sự công nhận trên MXH", 1, 5, 3)
            q18 = st.slider("Cảm thấy buồn/khó chịu liên quan đến MXH", 1, 5, 3)
            q19 = st.slider("Sở thích thay đổi thất thường do MXH", 1, 5, 3)
        submitted = st.form_submit_button("Dự đoán nguy cơ", type="primary")

    if submitted:
        row = {
            "Age": age,
            "Use_SM": 1 if use_sm == "Có" else 0,
            "Q9_Purposeless_Use": q9, "Q10_Distracted_Busy": q10,
            "Q11_Restless": q11, "Q12_Easily_Distracted": q12,
            "Q13_Worries": q13, "Q14_Concentration_Diff": q14,
            "Q15_Compare_Success": q15, "Q16_Compare_Feel": q16,
            "Q17_Seek_Validation": q17, "Q18_Depressed": q18,
            "Q19_Interest_Fluctuate": q19, "Num_Platforms": num_platforms,
            "Has_TikTok": int("TikTok" in platforms),
            "Has_Instagram": int("Instagram" in platforms),
            "Has_YouTube": int("YouTube" in platforms),
            "Has_Facebook": int("Facebook" in platforms),
            "Avg_Time": avg_time,
            "Gender_Female": int(gender == "Nữ"),
            "Gender_Male": int(gender == "Nam"),
            "Gender_Other": int(gender == "Khác"),
            "Rel_Divorced": int(relationship == "Đã ly hôn"),
            "Rel_In a relationship": int(relationship == "Đang trong mối quan hệ"),
            "Rel_Married": int(relationship == "Đã kết hôn"),
            "Rel_Single": int(relationship == "Độc thân"),
            "Occ_Retired": int(occupation == "Đã nghỉ hưu"),
            "Occ_Salaried Worker": int(occupation == "Người làm công ăn lương"),
            "Occ_School Student": int(occupation == "Học sinh"),
            "Occ_University Student": int(occupation == "Sinh viên đại học"),
        }
        input_df = pd.DataFrame([row])[list(model.feature_names_in_)]
        pred = int(model.predict(input_df)[0])
        probability = model.predict_proba(input_df)[0]
        class_one_index = list(model.classes_).index(1)
        risk_prob = float(probability[class_one_index]) * 100

        if pred == 1:
            st.error(f"Mô hình dự đoán: Lớp 1 - Nguy cơ mất ngủ cao (Target_Sleep = 1). Xác suất mô hình: {risk_prob:.1f}%.")
        else:
            st.success(f"Mô hình dự đoán: Lớp 0 - Bình thường, nguy cơ mất ngủ thấp (Target_Sleep = 0). Xác suất mô hình cho Lớp 1: {risk_prob:.1f}%.")
        st.caption("Xác suất là đầu ra của mô hình Random Forest trên bộ dữ liệu nghiên cứu; không thể diễn giải thành xác suất chẩn đoán lâm sàng.")
