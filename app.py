import streamlit as st
import pandas as pd
import pickle
import numpy as np

# 1. 页面基本设置
st.set_page_config(page_title="临床结局风险预测系统", layout="centered")
st.title("临床结局风险预测系统")
st.markdown("---")
st.write("请输入患者的相关临床特征，系统将基于支持向量机(SVM)模型自动评估发生特定结局事件的概率及风险层级。")

# 2. 缓存并加载模型
# 使用 @st.cache_resource 确保模型只加载一次，提高网页运行速度
@st.cache_resource
def load_model():
    # 确保 svm_model.pkl 与当前 app.py 在同一目录下 [cite: 346-348]
    try:
        with open("svm_model.pkl", "rb") as f:
            model = pickle.load(f)
        return model
    except FileNotFoundError:
        st.error("找不到模型文件 'svm_model.pkl'，请确保它已放置在正确位置。")
        return None

model = load_model()

# 3. 构建用户输入界面
st.subheader("患者特征录入")

# 将输入框分为两列以美化排版
col1, col2 = st.columns(2)

with col1:
    # 分类变量输入 (假设 0/1 或多分类)
    ett_48h = st.selectbox("ETT_48H (气管插管时间)", options=[0, 1], index=0)
    position = st.selectbox("POSITION (体位)", options=[0, 1, 2], index=0)
    # 连续变量输入
    age = st.number_input("AGE (年龄)", min_value=18.0, max_value=120.0, value=60.0, step=1.0)
    bmi = st.number_input("BMI (体重指数)", min_value=10.0, max_value=60.0, value=24.0, step=0.1)

with col2:
    op_dur = st.number_input("OP_DUR (手术时长/分钟)", min_value=0.0, max_value=1000.0, value=120.0, step=10.0)
    d_dimer = st.number_input("D_DIMER (D-二聚体)", min_value=0.00, value=0.50, step=0.10)
    crp = st.number_input("CRP (C反应蛋白)", min_value=0.0, value=10.0, step=1.0)
    time_sbp = st.number_input("Time_with_SBP_lt65 (收缩压<65时长)", min_value=0.0, value=0.0, step=5.0)

st.markdown("---")

# 4. 构建预测逻辑与结果展示
if st.button("开始风险评估", type="primary"):
    if model is not None:
        # 将用户的输入组织成模型所需的数据框格式
        input_dict = {
            'ETT_48H': [ett_48h],
            'POSITION': [position],
            'AGE': [age],
            'BMI': [bmi],
            'OP_DUR': [op_dur],
            'D_DIMER': [d_dimer],
            'CRP': [crp],
            'Time_with_SBP_lt65': [time_sbp]
        }
        input_df = pd.DataFrame(input_dict)
        
        try:
            # 调用模型预测概率 [cite: 359]
            # predict_proba 返回形式为 [[类0概率, 类1概率]]，取[:, 1]即为阳性概率
            prob = model.predict_proba(input_df)[0][1]
            
            # 显示预测结果
            st.subheader("评估结果")
            st.metric(label="预测发生结局事件的概率", value=f"{prob:.2%}")
            
            # 绘制进度条直观展示概率大小
            st.progress(float(prob))
            
            # 风险分组逻辑 [cite: 997-1002]
            # ★注意：请将下方的 0.3 和 0.7 替换为你代码中实际计算出的 t_low_svm 和 t_high_svm [cite: 988]
            t_low = 0.30  
            t_high = 0.70 
            
            if prob < t_low:
                st.success("根据模型评估，该患者属于：**低风险 (Low Risk)**")
            elif prob < t_high:
                st.warning("根据模型评估，该患者属于：**中风险 (Medium Risk)**")
            else:
                st.error("根据模型评估，该患者属于：**高风险 (High Risk)**")
                
        except Exception as e:
            st.error(f"预测过程中出现错误：{e}。请检查输入的特征格式是否与训练时完全一致。")