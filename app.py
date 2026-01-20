# import streamlit as st
# import pandas as pd
# from sklearn.ensemble import RandomForestClassifier
# from sklearn.model_selection import train_test_split
# import altair as alt

# # ===============================================
# # 1. إعداد البيانات
# # ===============================================
# df = pd.read_csv('dataset.csv', encoding='utf-8')

# SEX_MAP = {'Male': 0, 'Female': 1}
# ELECTIVE_MAP = {'Elective': 0, 'Emergency': 1}
# SURGERY_MAP = {'Abdominal':0,'Cardiac':1,'ENT':2,'Gynecology':3,
#                'Orthopedic':4,'Urology':5,'Vascular':6}

# df['sex'] = df['sex'].map(SEX_MAP)
# df['elective'] = df['elective'].map(ELECTIVE_MAP)
# df['surgery_type'] = df['surgery_type'].map(SURGERY_MAP)

# X = df.drop(['hours_to_discharge','discharged'], axis=1)
# y = df['discharged']

# X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# model = RandomForestClassifier(n_estimators=100, random_state=42)
# model.fit(X_train, y_train)

# # ===============================================
# # 2. واجهة المستخدم المحسنة
# # ===============================================
# st.set_page_config(page_title="Patient Discharge Prediction", page_icon="🏥", layout="wide")
# st.title("🏥 Patient Discharge Prediction")

# with st.sidebar:
#     st.header("📝 Enter Patient Data")
#     with st.expander("Patient Info"):
#         age = st.number_input("Age", min_value=0, max_value=120, value=45)
#         sex = st.selectbox("Sex", ["Male","Female"])
#         ASA_score = st.number_input("ASA Score", min_value=1, max_value=5, value=3)
#         comorbidity_index = st.number_input("Comorbidity Index", min_value=0, max_value=20, value=5)
#     with st.expander("Surgery Info"):
#         surgery_type = st.selectbox("Surgery Type", list(SURGERY_MAP.keys()))
#         elective = st.selectbox("Elective/Emergency", ["Elective","Emergency"])
#         operation_duration_min = st.number_input("Operation Duration (min)", min_value=0, value=120)
#         blood_loss_ml = st.number_input("Blood Loss (ml)", min_value=0, value=200)
#     with st.expander("Post-op Info"):
#         icu_admit_postop = st.selectbox("ICU Admit Post-op", [0,1])
#         postop_complication = st.selectbox("Post-op Complication", [0,1])

# new_patient = pd.DataFrame([{
#     'age': age,
#     'sex': SEX_MAP[sex],
#     'ASA_score': ASA_score,
#     'comorbidity_index': comorbidity_index,
#     'surgery_type': SURGERY_MAP[surgery_type],
#     'elective': ELECTIVE_MAP[elective],
#     'operation_duration_min': operation_duration_min,
#     'blood_loss_ml': blood_loss_ml,
#     'icu_admit_postop': icu_admit_postop,
#     'postop_complication': postop_complication
# }])
# new_patient = new_patient[X.columns]

# prediction_proba = model.predict_proba(new_patient)[0]
# prediction = model.predict(new_patient)[0]

# # ===============================================
# # 3. عرض النتائج
# # ===============================================
# st.subheader("📊 Prediction Results")
# if prediction == 1:
#     st.success(f"✅ Patient will be successfully discharged (Probability: {prediction_proba[1]:.2f})")
# else:
#     st.error(f"⚠️ Patient may not be discharged / Risk of complication or prolonged stay (Probability: {prediction_proba[0]:.2f})")

# # Probabilities as a tall, colorful bar chart using Altair
# st.subheader("📈 Prediction Probabilities")
# prob_df = pd.DataFrame({
#     'Outcome': ['Not Discharged (0)', 'Successfully Discharged (1)'],
#     'Probability': [prediction_proba[0], prediction_proba[1]]
# })

# chart = alt.Chart(prob_df).mark_bar(cornerRadiusTopLeft=5, cornerRadiusTopRight=5, size=60).encode(
#     x=alt.X('Outcome', sort=None, title='Outcome'),
#     y=alt.Y('Probability', title='Probability'),
#     color=alt.Color('Outcome', scale=alt.Scale(domain=['Not Discharged (0)','Successfully Discharged (1)'],
#                                                range=['#e74c3c', '#2ecc71'])),
#     tooltip=['Outcome', 'Probability']
# ).properties(height=400)

# st.altair_chart(chart, use_container_width=True)
#===============================================================================

import streamlit as st
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
import altair as alt

# ===============================================
# 1. إعداد البيانات
# ===============================================
df = pd.read_csv('dataset.csv', encoding='utf-8')

SEX_MAP = {'Male': 0, 'Female': 1}
ELECTIVE_MAP = {'Elective': 0, 'Emergency': 1}
SURGERY_MAP = {'Abdominal':0,'Cardiac':1,'ENT':2,'Gynecology':3,
               'Orthopedic':4,'Urology':5,'Vascular':6}

df['sex'] = df['sex'].map(SEX_MAP)
df['elective'] = df['elective'].map(ELECTIVE_MAP)
df['surgery_type'] = df['surgery_type'].map(SURGERY_MAP)

X = df.drop(['hours_to_discharge','discharged'], axis=1)
y = df['discharged']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# ===============================================
# 2. واجهة المستخدم في sidebar باستخدام Tabs
# ===============================================
st.set_page_config(page_title="Patient Discharge Prediction", page_icon="🏥", layout="wide")
st.title("🏥 Patient Discharge Prediction")

with st.sidebar:
    st.header("📝 Enter Patient Data")
    
    # Create tabs in sidebar
    tabs = st.tabs(["Patient Info", "Surgery Info", "Post-op Info"])
    
    with tabs[0]:
        age = st.number_input("Age", min_value=0, max_value=120, value=45)
        sex = st.selectbox("Sex", ["Male","Female"])
        ASA_score = st.number_input("ASA Score", min_value=1, max_value=5, value=3)
        comorbidity_index = st.number_input("Comorbidity Index", min_value=0, max_value=20, value=5)
    
    with tabs[1]:
        surgery_type = st.selectbox("Surgery Type", list(SURGERY_MAP.keys()))
        elective = st.selectbox("Elective/Emergency", ["Elective","Emergency"])
        operation_duration_min = st.number_input("Operation Duration (min)", min_value=0, value=120)
        blood_loss_ml = st.number_input("Blood Loss (ml)", min_value=0, value=200)
    
    with tabs[2]:
        icu_admit_postop = st.selectbox("ICU Admit Post-op", [0,1])
        postop_complication = st.selectbox("Post-op Complication", [0,1])

# ===============================================
# 3. التحضير للتنبؤ
# ===============================================
new_patient = pd.DataFrame([{
    'age': age,
    'sex': SEX_MAP[sex],
    'ASA_score': ASA_score,
    'comorbidity_index': comorbidity_index,
    'surgery_type': SURGERY_MAP[surgery_type],
    'elective': ELECTIVE_MAP[elective],
    'operation_duration_min': operation_duration_min,
    'blood_loss_ml': blood_loss_ml,
    'icu_admit_postop': icu_admit_postop,
    'postop_complication': postop_complication
}])
new_patient = new_patient[X.columns]

prediction_proba = model.predict_proba(new_patient)[0]
prediction = model.predict(new_patient)[0]

# ===============================================
# 4. عرض النتائج
# ===============================================
st.subheader("📊 Prediction Results")
if prediction == 1:
    st.success(f"✅ Patient will be successfully discharged (Probability: {prediction_proba[1]:.2f})")
else:
    st.error(f"⚠️ Patient may not be discharged / Risk of complication or prolonged stay (Probability: {prediction_proba[0]:.2f})")

# Probabilities chart
st.subheader("📈 Prediction Probabilities")
prob_df = pd.DataFrame({
    'Outcome': ['Not Discharged (0)', 'Successfully Discharged (1)'],
    'Probability': [prediction_proba[0], prediction_proba[1]]
})

chart = alt.Chart(prob_df).mark_bar(cornerRadiusTopLeft=5, cornerRadiusTopRight=5, size=60).encode(
    x=alt.X('Outcome', sort=None, title='Outcome'),
    y=alt.Y('Probability', title='Probability'),
    color=alt.Color('Outcome', scale=alt.Scale(domain=['Not Discharged (0)','Successfully Discharged (1)'],
                                               range=['#e74c3c', '#2ecc71'])),
    tooltip=['Outcome', 'Probability']
).properties(height=400)

st.altair_chart(chart, use_container_width=True)
