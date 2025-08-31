#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
信贷风险预测分析程序
简单直接版本，确保能够正常运行
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import os

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

def main():
    print("=" * 50)
    print("信贷风险预测分析程序")
    print("=" * 50)
    
    # 1. 加载数据
    print("\n1. 加载数据...")
    try:
        df = pd.read_csv('credit_risk_dataset.csv')
        print(f"数据加载成功！共 {len(df)} 条记录")
        print(f"列名: {list(df.columns)}")
    except Exception as e:
        print(f"数据加载失败: {e}")
        return
    
    # 2. 基本数据信息
    print("\n2. 数据基本信息:")
    print(f"数据形状: {df.shape}")
    print("\n前5行数据:")
    print(df.head())
    
    # 3. 缺失值检查
    print("\n3. 缺失值检查:")
    missing = df.isnull().sum()
    print(missing[missing > 0])
    
    # 4. 目标变量分析
    print("\n4. 目标变量分析:")
    target_counts = df['loan_status'].value_counts()
    print(target_counts)
    print(f"违约率: {df['loan_status'].mean()*100:.2f}%")
    
    # 5. 数据预处理
    print("\n5. 数据预处理...")
    
    # 处理缺失值
    df['person_emp_length'] = df['person_emp_length'].fillna(df['person_emp_length'].median())
    df['loan_int_rate'] = df['loan_int_rate'].fillna(df['loan_int_rate'].median())
    
    # 处理分类变量
    le = LabelEncoder()
    df['cb_person_default_on_file'] = le.fit_transform(df['cb_person_default_on_file'])
    
    # 信用等级映射
    grade_map = {'A': 1, 'B': 2, 'C': 3, 'D': 4, 'E': 5, 'F': 6, 'G': 7}
    df['loan_grade'] = df['loan_grade'].map(grade_map)
    
    # 独热编码
    categorical_cols = ['person_home_ownership', 'loan_intent']
    df_encoded = pd.get_dummies(df, columns=categorical_cols, drop_first=True)
    
    print(f"预处理后数据形状: {df_encoded.shape}")
    
    # 6. 特征工程
    print("\n6. 特征工程...")
    df_encoded['debt_to_income'] = df_encoded['loan_amnt'] / df_encoded['person_income']
    df_encoded['loan_to_income_ratio'] = df_encoded['loan_amnt'] / df_encoded['person_income']
    
    # 7. 准备训练数据
    print("\n7. 准备训练数据...")
    X = df_encoded.drop('loan_status', axis=1)
    y = df_encoded['loan_status']
    
    # 数据划分
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
    
    # 标准化
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    print(f"训练集大小: {X_train.shape}")
    print(f"测试集大小: {X_test.shape}")
    
    # 8. 训练模型
    print("\n8. 训练模型...")
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train_scaled, y_train)
    
    # 9. 模型评估
    print("\n9. 模型评估...")
    y_pred = model.predict(X_test_scaled)
    
    accuracy = accuracy_score(y_test, y_pred)
    print(f"准确率: {accuracy:.4f}")
    
    print("\n分类报告:")
    print(classification_report(y_test, y_pred))
    
    print("\n混淆矩阵:")
    cm = confusion_matrix(y_test, y_pred)
    print(cm)
    
    # 10. 特征重要性
    print("\n10. 特征重要性:")
    feature_importance = pd.DataFrame({
        'feature': X.columns,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=False)
    
    print("前10个最重要特征:")
    print(feature_importance.head(10))
    
    # 11. 创建风险评分
    print("\n11. 创建风险评分...")
    probabilities = model.predict_proba(X_test_scaled)[:, 1]
    
    # 简单的风险评分 (300-850)
    scores = 300 + (probabilities * 550)
    
    results = pd.DataFrame({
        'actual': y_test,
        'predicted': y_pred,
        'probability': probabilities,
        'risk_score': scores
    })
    
    print("\n风险评分示例:")
    print(results.head(10))
    
    # 12. 保存结果
    print("\n12. 保存结果...")
    
    # 保存预测结果
    results.to_csv('prediction_results.csv', index=False)
    print("预测结果已保存为: prediction_results.csv")
    
    # 保存特征重要性
    feature_importance.to_csv('feature_importance.csv', index=False)
    print("特征重要性已保存为: feature_importance.csv")
    
    # 保存模型评估报告
    with open('model_report.txt', 'w', encoding='utf-8') as f:
        f.write("信贷风险预测模型评估报告\n")
        f.write("=" * 50 + "\n\n")
        f.write(f"数据集大小: {len(df)}\n")
        f.write(f"特征数量: {X.shape[1]}\n")
        f.write(f"违约率: {df['loan_status'].mean()*100:.2f}%\n\n")
        f.write(f"模型准确率: {accuracy:.4f}\n\n")
        f.write("分类报告:\n")
        f.write(classification_report(y_test, y_pred))
        f.write("\n混淆矩阵:\n")
        f.write(str(cm))
        f.write("\n\n前10个最重要特征:\n")
        f.write(feature_importance.head(10).to_string())
    
    print("模型评估报告已保存为: model_report.txt")
    
    # 13. 简单可视化
    print("\n13. 生成可视化图表...")
    
    try:
        # 目标变量分布图
        plt.figure(figsize=(8, 6))
        df['loan_status'].value_counts().plot(kind='bar')
        plt.title('贷款状态分布')
        plt.xlabel('状态 (0=正常, 1=违约)')
        plt.ylabel('数量')
        plt.savefig('loan_status_distribution.png')
        plt.close()
        
        # 特征重要性图
        plt.figure(figsize=(10, 6))
        top_features = feature_importance.head(10)
        plt.barh(top_features['feature'], top_features['importance'])
        plt.title('特征重要性')
        plt.xlabel('重要性')
        plt.tight_layout()
        plt.savefig('feature_importance.png')
        plt.close()
        
        # 风险评分分布
        plt.figure(figsize=(10, 6))
        plt.hist(scores, bins=50, alpha=0.7)
        plt.title('风险评分分布')
        plt.xlabel('风险评分')
        plt.ylabel('频数')
        plt.savefig('risk_score_distribution.png')
        plt.close()
        
        print("可视化图表已保存:")
        print("- loan_status_distribution.png")
        print("- feature_importance.png")
        print("- risk_score_distribution.png")
        
    except Exception as e:
        print(f"图表生成失败: {e}")
    
    # 14. 业务建议
    print("\n14. 业务建议:")
    print("=" * 50)
    print("风险等级划分:")
    print("- 300-500分: 低风险，建议通过")
    print("- 500-650分: 中等风险，建议审核")
    print("- 650-850分: 高风险，建议拒绝")
    print()
    print("关键风险因素:")
    for i, row in feature_importance.head(5).iterrows():
        print(f"{i+1}. {row['feature']}")
    
    print()
    print("模型性能总结:")
    print(f"- 准确率: {accuracy:.4f}")
    print(f"- 数据集: {len(df)} 条记录")
    print(f"- 特征数: {X.shape[1]} 个")
    
    print("\n" + "=" * 50)
    print("分析完成！")
    print("=" * 50)

if __name__ == "__main__":
    main()