import streamlit as st
import pandas as pd
import numpy as np
import joblib

# ================= LOAD MODEL =================

# 👉 Project 1
model_price = joblib.load("model_pipeline.pkl")
# (Pipeline đã xử lý scaler + model)



# 👉 Project 2 - Recommendation
hybrid_sim = joblib.load("hybrid_sim.pkl")
df_recommend = joblib.load("df_recommend.pkl")

# 👉 Project 2 - Clustering (optional)
# model_cluster = joblib.load("model_cluster.pkl")


# ================= UI =================

st.image("group7Banner.png", width='stretch')

st.markdown(
    "<h2 style='text-align: center; color: orange;'>"
    "Dự đoán giá nhà – Gợi ý nhà phù hợp"
    "</h2>",
    unsafe_allow_html=True
)

menu = [
    "🏠 Home",
    "💰 Dự đoán giá nhà",
    "🏡 Gợi ý nhà",
    "📊 Phân cụm BĐS",
    "👥 Nhóm"
]

choice = st.sidebar.selectbox("Menu", menu)


# ================= HOME =================
if choice == "🏠 Home":

    st.markdown("""
    ## 🎯 Ứng dụng Data Science trong bất động sản

    Ứng dụng hỗ trợ:
    - 💰 Dự đoán giá nhà
    - 🚨 Phát hiện bất thường
    - 🏡 Gợi ý nhà tương tự
    - 📊 Phân cụm bất động sản

    👉 Giúp người dùng ra quyết định chính xác hơn
    """)


# ================= PROJECT 1 =================
elif choice == "💰 Dự đoán giá nhà":

    st.subheader("💰 Dự đoán giá nhà")

    # ===== INPUT =====
    dien_tich = st.number_input("📐 Diện tích (m²)", min_value=1)

    so_phong_ngu = st.slider("🛏️ Phòng ngủ", 0, 10, 2)
    so_phong_tam = st.slider("🛁 Phòng tắm", 0, 10, 1)
    so_tang = st.slider("🏢 Số tầng", 0, 10, 1)

    khu_vuc = st.selectbox("📍 Khu vực", ["Phú Nhuận", "Gò Vấp", "Bình Thạnh"])

    # ===== BUTTON =====
    if st.button("🚀 Dự đoán", key="predict_price"):

        import pandas as pd
        import numpy as np

        # ===== FIX QUAN TRỌNG: TÍNH CHIỀU NGANG/DÀI =====
        chieu_ngang = np.sqrt(dien_tich)
        chieu_dai = np.sqrt(dien_tich)

        # ===== encode khu vực =====
        e_govap = 1 if khu_vuc == "Gò Vấp" else 0
        e_phunhuan = 1 if khu_vuc == "Phú Nhuận" else 0
        # Bình Thạnh = (0,0)

        # ===== input đúng format model =====
        input_data = pd.DataFrame([{
            "dien_tich": dien_tich,
            "loai_hinh": 1,
            "giay_to_phap_ly": 1,
            "so_phong_ngu": so_phong_ngu,
            "so_phong_ve_sinh": so_phong_tam,
            "tong_so_tang": so_tang,
            "tinh_trang_noi_that": 1,
            "dac_diem": 1,
            "chieu_ngang": chieu_ngang,
            "chieu_dai": chieu_dai,
            "e_Quận Gò Vấp": e_govap,
            "e_Quận Phú Nhuận": e_phunhuan
        }])

        # ===== DEBUG (có thể xóa sau) =====
        st.write("📊 Input model:", input_data)

        # ===== PREDICT =====
        result = model_price.predict(input_data)

        # 👉 vì bạn dùng log(price / 1e9)
        result = np.exp(result) * 1e9

        # ===== HIỂN THỊ =====
        st.success(f"💰 Giá dự đoán: {int(result[0]):,} VND")

        # ===== ANOMALY (simple rule) =====
        st.markdown("### 🚨 Kiểm tra bất thường")

        if result[0] < 500_000_000 or result[0] > 20_000_000_000:
            st.error("⚠️ Nhà có dấu hiệu bất thường!")
        else:
            st.success("✅ Nhà bình thường")

        # ===== HIỂN THỊ THÊM =====
        st.info(f"📏 Kích thước ước tính: {chieu_ngang:.1f} x {chieu_dai:.1f} m")




# ================= PROJECT 2 =================
elif choice == "🏡 Gợi ý nhà":

    st.subheader("🏡 Gợi ý nhà tương tự")

    idx = st.number_input("Chọn ID nhà", 0, len(df_recommend)-1, 0)

    def recommend_hybrid(idx, top_n=5):
        sim_scores = list(enumerate(hybrid_sim[idx]))
        sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
        sim_scores = sim_scores[1:top_n+1]

        indices = [i[0] for i in sim_scores]

        result = df_recommend.iloc[indices][[
            "tieu_de",
            "gia_ban",
            "dien_tich",
            "quan"
        ]].copy()

        result["similarity"] = [round(sim_scores[i][1], 3) for i in range(len(sim_scores))]

        return result

    if st.button("🔍 Gợi ý", key="recommend_btn"):
        rec_df = recommend_hybrid(idx)
        st.dataframe(rec_df, use_container_width=True)


# ================= CLUSTER =================
elif choice == "📊 Phân cụm BĐS":

    st.subheader("📊 Phân cụm nhà")

    if "cluster" in df_recommend.columns:
        st.dataframe(df_recommend[["tieu_de", "gia_ban", "cluster"]])
    else:
        st.warning("⚠️ Chưa có dữ liệu phân cụm")


# ================= TEAM =================
elif choice == "👥 Nhóm":   
    st.subheader("[Đồ án TN Data Science](https://csc.edu.vn/data-science-machine-learning/Do-An-Tot-Nghiep-Data-Science---Machine-Learning_229)")

    st.write("""### Có 2 chủ đề trong khóa học:    
    - Project 1: Dự đoán giá nhà, phát hiện tin đăng bán nhà bất thường
    - Project 2: Hệ thống gợi ý nhà dựa trên nội dung, phân cụm nhà
    """)

    st.markdown("## 👥 Thông tin & Phân công nhóm")

    import pandas as pd

    data = {
        "Thành viên": [
            "Huỳnh Lê Xuân Ánh",
            "Nguyễn Thị Tuyết Vân",
            "Đặng Đức Duy"
        ],
        "Project 1": [
            "Xử lý dữ liệu, xây dựng models ML thường (Python)",
            "Xây dựng models trong môi trường PySpark",
            "Phát hiện giá bất thường, báo cáo"
        ],
        "Project 2": [
            "Recommendation System (Scikit-learn)",
            "Phân cụm dữ liệu BĐS (Scikit-learn & PySpark)",
            "Data & Preprocessing"
        ],
        "GUI": [
            "Tích hợp mô hình dự đoán & phát hiện bất thường, triển khai hệ thống",
            "Tích hợp hệ thống gợi ý & phân cụm vào ứng dụng",
            "Thiết kế giao diện & trải nghiệm người dùng"
        ],
        "Email": [
            "huynhlexuananh2002@gmail.com",
            "tuyetvan1418393@gmail.com",
            "duydd1411@gmail.com"
        ]
    }

    df = pd.DataFrame(data)

    st.dataframe(df, use_container_width=True)