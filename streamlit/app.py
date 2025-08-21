# import streamlit as st
# import pandas as pd
# import pickle  # Menggunakan pickle untuk memuat model/pipeline
# import matplotlib.pyplot as plt  # Untuk membuat pie chart

# # Judul aplikasi dengan emoji dan gaya
# st.title("📊 Customer Churn Prediction for Telco Company")
# st.markdown("""
#     <style>
#         .big-font {
#             font-size:20px !important;
#             color: #4CAF50; /* Hijau untuk teks penting */
#         }
#         .result-table {
#             background-color: #f9f9f9;
#             padding: 10px;
#             border-radius: 5px;
#             box-shadow: 0 2px 5px rgba(0,0,0,0.1);
#         }
#     </style>
# """, unsafe_allow_html=True)

# # Upload file CSV dengan penjelasan tambahan
# st.markdown('<p class="big-font">Upload your dataset (CSV format):</p>', unsafe_allow_html=True)
# uploaded_file = st.file_uploader("", type=["csv"], help="Upload a CSV file containing customer data.")

# # Memuat pipeline dari file .sav (menggunakan pickle)
# @st.cache_resource
# def load_pipeline():
#     with open("easy_ensemble.sav", "rb") as file:  # Ganti dengan path ke file pipeline Anda
#         pipeline = pickle.load(file)
#     return pipeline

# pipeline = load_pipeline()

# # Fungsi untuk segmentasi pelanggan berdasarkan tenure
# def segment_by_tenure(tenure):
#     if 0 <= tenure <= 6:
#         return "New Customers"
#     elif 6 < tenure <= 12:
#         return "Growing Customers"
#     elif 12 < tenure <= 36:
#         return "Mid-term Customers"
#     elif 36 < tenure <= 72:
#         return "Long-term Customers"
#     else:
#         return "Unknown"

# # Fungsi untuk segmentasi pelanggan berdasarkan TotalCharges
# def segment_by_totalcharges(total_charges):
#     if 0 <= total_charges <= 670:
#         return "Low Spender"
#     elif 670 < total_charges <= 2656:
#         return "Mid Spender"
#     elif 2656 < total_charges <= 8684.8:
#         return "High Spender"
#     else:
#         return "Unknown"

# if uploaded_file is not None:
#     # Membaca file CSV
#     df = pd.read_csv(uploaded_file)
    
#     # Menampilkan preview data dengan gaya tabel
#     st.markdown('<p class="big-font">Data Preview:</p>', unsafe_allow_html=True)
#     st.dataframe(df.head().style.set_properties(**{'background-color': '#f3f3f3', 'color': '#333'}))

#     # Prediksi churn menggunakan pipeline
#     st.subheader("🔮 Predict Churn and Customer Segmentation")
#     if st.button("Predict", key="predict_button"):
#         # Menambahkan spinner untuk efek loading
#         with st.spinner("Predicting..."):
#             predictions = pipeline.predict(df)  # Pipeline otomatis melakukan preprocessing
        
#         # Menambahkan kolom prediksi ke dataframe
#         df['Churn_Prediction'] = predictions

#         # Menambahkan segmentasi pelanggan berdasarkan tenure dan TotalCharges
#         df['Customer_Segment_Tenure'] = df['tenure'].apply(segment_by_tenure)
#         df['Customer_Segment_Spending'] = df['TotalCharges'].apply(segment_by_totalcharges)

#         # Menampilkan hasil prediksi dan segmentasi dalam tabel yang dirancang lebih baik
#         st.markdown('<p class="big-font">Prediction Results:</p>', unsafe_allow_html=True)
#         st.markdown('<div class="result-table">', unsafe_allow_html=True)
#         st.dataframe(df[['Churn_Prediction', 'Customer_Segment_Tenure', 'Customer_Segment_Spending']].style.applymap(
#             lambda x: f"background-color: {'#FFCCCC' if x == 1 else '#E6FFE6'}",
#             subset=['Churn_Prediction']
#         ))  # Warna merah muda untuk churn, hijau muda untuk tidak churn
#         st.markdown('</div>', unsafe_allow_html=True)

#         # Menghitung jumlah churn dan non-churn
#         churn_count = df['Churn_Prediction'].sum()
#         non_churn_count = len(df) - churn_count
#         total_customers = len(df)

#         # Menampilkan ringkasan statistik
#         st.markdown(f"""
#             <p class="big-font">
#                 📊 Summary:<br>
#                 Total Customers: {total_customers}<br>
#                 Predicted Churn: {churn_count} ({churn_count / total_customers * 100:.2f}%)<br>
#                 Predicted Non-Churn: {non_churn_count} ({non_churn_count / total_customers * 100:.2f}%)
#             </p>
#         """, unsafe_allow_html=True)

#         # Membuat pie chart
#         st.subheader("📊 Churn vs Non-Churn Distribution")
#         fig, ax = plt.subplots(figsize=(6, 6))
#         labels = ['Churn', 'Non-Churn']
#         sizes = [churn_count, non_churn_count]
#         colors = ['#FF6347', '#4682B4']  # Merah untuk churn, biru untuk non-churn
#         explode = (0.1, 0)  # Meledakkan bagian churn untuk menonjolkan
#         ax.pie(sizes, explode=explode, labels=labels, colors=colors, autopct='%1.1f%%',
#                shadow=True, startangle=90)
#         ax.axis('equal')  # Equal aspect ratio ensures that pie is drawn as a circle.
#         st.pyplot(fig)  # Menampilkan pie chart di Streamlit

# else:
#     st.info("Please upload a CSV file to proceed.")

import streamlit as st
import pandas as pd
import pickle  # Menggunakan pickle untuk memuat model/pipeline
import matplotlib.pyplot as plt  # Untuk membuat pie chart

# Judul aplikasi dengan emoji dan gaya
st.title("📊 Customer Churn Prediction for Telco Company")
st.markdown("""
    <style>
        .big-font {
            font-size:20px !important;
            color: #4CAF50; /* Hijau untuk teks penting */
        }
        .result-table {
            background-color: #f9f9f9;
            padding: 10px;
            border-radius: 5px;
            box-shadow: 0 2px 5px rgba(0,0,0,0.1);
        }
    </style>
""", unsafe_allow_html=True)

# Upload file CSV dengan penjelasan tambahan
st.markdown('<p class="big-font">Upload your dataset (CSV format):</p>', unsafe_allow_html=True)
uploaded_file = st.file_uploader("", type=["csv"], help="Upload a CSV file containing customer data.")

# Memuat pipeline dari file .sav (menggunakan pickle)
@st.cache_resource
def load_pipeline():
    with open("catboost.sav", "rb") as file:  # Ganti dengan path ke file pipeline Anda
        pipeline = pickle.load(file)
    return pipeline

pipeline = load_pipeline()

# Fungsi untuk segmentasi pelanggan berdasarkan tenure
def segment_by_tenure(tenure):
    if 0 <= tenure <= 6:
        return "New Customers"
    elif 6 < tenure <= 12:
        return "Growing Customers"
    elif 12 < tenure <= 36:
        return "Mid-term Customers"
    elif 36 < tenure <= 72:
        return "Long-term Customers"
    else:
        return "Unknown"

# Fungsi untuk segmentasi pelanggan berdasarkan TotalCharges
def segment_by_totalcharges(total_charges):
    if 0 <= total_charges <= 670:
        return "Low Spender"
    elif 670 < total_charges <= 2656:
        return "Mid Spender"
    elif 2656 < total_charges <= 8684.8:
        return "High Spender"
    else:
        return "Unknown"

if uploaded_file is not None:
    # Membaca file CSV
    df = pd.read_csv(uploaded_file)
    
    # Menampilkan preview data dengan gaya tabel
    st.markdown('<p class="big-font">Data Preview:</p>', unsafe_allow_html=True)
    st.dataframe(df.head().style.set_properties(**{'background-color': '#f3f3f3', 'color': '#333'}))

    # Prediksi churn menggunakan pipeline
    st.subheader("🔮 Predict Churn and Customer Segmentation")
    if st.button("Predict", key="predict_button"):
        # Menambahkan spinner untuk efek loading
        with st.spinner("Predicting..."):
            predictions = pipeline.predict(df)  # Pipeline otomatis melakukan preprocessing
        
        # Menambahkan kolom prediksi ke dataframe
        df['Churn_Prediction'] = predictions

        # Menambahkan segmentasi pelanggan berdasarkan tenure dan TotalCharges
        df['Customer_Segment_Tenure'] = df['tenure'].apply(segment_by_tenure)
        df['Customer_Segment_Spending'] = df['TotalCharges'].apply(segment_by_totalcharges)

        # Menampilkan hasil prediksi dan segmentasi dalam tabel yang dirancang lebih baik
        st.markdown('<p class="big-font">Prediction Results:</p>', unsafe_allow_html=True)
        st.markdown('<div class="result-table">', unsafe_allow_html=True)
        st.dataframe(df[['Churn_Prediction', 'Customer_Segment_Tenure', 'Customer_Segment_Spending']].style.applymap(
            lambda x: f"background-color: {'#FFCCCC' if x == 1 else '#E6FFE6'}",
            subset=['Churn_Prediction']
        ))  # Warna merah muda untuk churn, hijau muda untuk tidak churn
        st.markdown('</div>', unsafe_allow_html=True)

        # Menghitung jumlah churn dan non-churn
        churn_count = df['Churn_Prediction'].sum()
        non_churn_count = len(df) - churn_count
        total_customers = len(df)

        # Menampilkan ringkasan statistik
        st.markdown(f"""
            <p class="big-font">
                📊 Summary:<br>
                Total Customers: {total_customers}<br>
                Predicted Churn: {churn_count} ({churn_count / total_customers * 100:.2f}%)<br>
                Predicted Non-Churn: {non_churn_count} ({non_churn_count / total_customers * 100:.2f}%)
            </p>
        """, unsafe_allow_html=True)

        # Membuat pie chart
        st.subheader("📊 Churn vs Non-Churn Distribution")
        fig, ax = plt.subplots(figsize=(6, 6))
        labels = ['Churn', 'Non-Churn']
        sizes = [churn_count, non_churn_count]
        colors = ['#FF6347', '#4682B4']  # Merah untuk churn, biru untuk non-churn
        explode = (0.1, 0)  # Meledakkan bagian churn untuk menonjolkan
        ax.pie(sizes, explode=explode, labels=labels, colors=colors, autopct='%1.1f%%',
               shadow=True, startangle=90)
        ax.axis('equal')  # Equal aspect ratio ensures that pie is drawn as a circle.
        st.pyplot(fig)  # Menampilkan pie chart di Streamlit

        # Feature Importance
        st.subheader("🔍 Feature Importance")
        st.write("Below are the most important features and their values for customers predicted to churn.")

        # Ekstrak estimator dari pipeline jika ada
        if hasattr(pipeline, 'named_steps'):
            model = pipeline.named_steps['classifier']  # Ambil model dari pipeline
            preprocessor = pipeline.named_steps['preprocessor']  # Ambil preprocessor
            X_transformed = preprocessor.transform(df.drop(columns=['Churn'], errors='ignore'))
            feature_names = preprocessor.get_feature_names_out()  # Dapatkan nama fitur setelah preprocessing
        else:
            model = pipeline  # Jika pipeline tidak ada, langsung gunakan model
            X_transformed = df.drop(columns=['Churn'], errors='ignore')
            feature_names = df.drop(columns=['Churn'], errors='ignore').columns

        # Ekstrak feature importance
        if hasattr(model, 'feature_importances_'):
            feature_importances = model.feature_importances_
        elif hasattr(model, 'coef_'):
            feature_importances = model.coef_[0]  # Untuk Logistic Regression
        else:
            st.error("Model does not support feature importance or coefficients.")
            feature_importances = None

        if feature_importances is not None:
            # Buat dataframe untuk feature importance
            feature_importance_df = pd.DataFrame({
                'Feature': feature_names,
                'Importance': feature_importances
            }).sort_values(by='Importance', ascending=False)

            # Tampilkan top 5 fitur penting
            st.write("Top 5 Important Features:")
            st.dataframe(feature_importance_df.head())

            # Tampilkan nilai fitur untuk pelanggan yang diprediksi churn
            churn_customers = df[df['Churn_Prediction'] == 1]
            st.write("Values of Important Features for Customers Predicted to Churn:")
            st.dataframe(churn_customers[feature_importance_df['Feature'].head().values])

else:
    st.info("Please upload a CSV file to proceed.")