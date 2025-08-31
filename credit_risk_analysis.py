"""
信贷风险预测分析脚本
基于机器学习的借款人违约风险预测模型

运行方式：
pip install -r requirements.txt
python credit_risk_analysis.py
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve
from sklearn.impute import SimpleImputer
from imblearn.over_sampling import SMOTE
import warnings
warnings.filterwarnings('ignore')

# 设置中文字体和显示选项
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False
pd.set_option('display.max_columns', None)
pd.set_option('display.width', None)

class CreditRiskAnalyzer:
    def __init__(self, data_path='credit_risk_dataset.csv'):
        self.data_path = data_path
        self.df = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.models = {}
        self.best_model = None
        self.feature_importance = None
        
    def load_data(self):
        """加载数据"""
        print("=== 数据加载 ===")
        self.df = pd.read_csv(self.data_path)
        print(f"数据集形状: {self.df.shape}")
        print(f"数据集前5行:")
        print(self.df.head())
        return self.df
    
    def data_quality_check(self):
        """数据质量检查"""
        print("\n=== 数据质量检查 ===")
        
        # 检查缺失值
        missing_values = self.df.isnull().sum()
        print("缺失值统计:")
        print(missing_values[missing_values > 0])
        
        # 检查重复值
        duplicates = self.df.duplicated().sum()
        print(f"\n重复记录数: {duplicates}")
        
        # 检查异常值
        print("\n异常值分析:")
        numeric_cols = self.df.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            Q1 = self.df[col].quantile(0.25)
            Q3 = self.df[col].quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
            outliers = self.df[(self.df[col] < lower_bound) | (self.df[col] > upper_bound)][col].count()
            if outliers > 0:
                print(f"{col}: {outliers} 个异常值 ({outliers/len(self.df)*100:.2f}%)")
    
    def exploratory_analysis(self):
        """探索性数据分析"""
        print("\n=== 探索性数据分析 ===")
        
        # 目标变量分布
        plt.figure(figsize=(10, 6))
        self.df['loan_status'].value_counts().plot(kind='bar')
        plt.title('贷款状态分布')
        plt.xlabel('贷款状态 (0=正常, 1=违约)')
        plt.ylabel('数量')
        plt.savefig('loan_status_distribution.png')
        plt.close()
        
        target_dist = self.df['loan_status'].value_counts()
        print("目标变量分布:")
        print(target_dist)
        print(f"违约率: {self.df['loan_status'].mean()*100:.2f}%")
        
        # 数值特征分布
        numeric_features = ['person_age', 'person_income', 'person_emp_length', 'loan_amnt', 
                           'loan_int_rate', 'loan_percent_income', 'cb_person_cred_hist_length']
        
        plt.figure(figsize=(15, 10))
        for i, feature in enumerate(numeric_features, 1):
            plt.subplot(3, 3, i)
            sns.histplot(self.df[feature], kde=True)
            plt.title(f'{feature} 分布')
        plt.tight_layout()
        plt.savefig('numeric_features_distribution.png')
        plt.close()
        
        # 分类特征分布
        categorical_features = ['person_home_ownership', 'loan_intent', 'loan_grade', 'cb_person_default_on_file']
        
        plt.figure(figsize=(15, 10))
        for i, feature in enumerate(categorical_features, 1):
            plt.subplot(2, 2, i)
            self.df[feature].value_counts().plot(kind='bar')
            plt.title(f'{feature} 分布')
            plt.xticks(rotation=45)
        plt.tight_layout()
        plt.savefig('categorical_features_distribution.png')
        plt.close()
        
        # 相关性分析
        plt.figure(figsize=(12, 8))
        correlation_matrix = self.df[numeric_features + ['loan_status']].corr()
        sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0)
        plt.title('特征相关性热力图')
        plt.savefig('correlation_heatmap.png')
        plt.close()
        
        print("可视化图表已保存到当前目录")
    
    def preprocess_data(self):
        """数据预处理"""
        print("\n=== 数据预处理 ===")
        
        # 处理缺失值
        print("处理缺失值...")
        numeric_imputer = SimpleImputer(strategy='median')
        self.df['person_emp_length'] = numeric_imputer.fit_transform(self.df[['person_emp_length']])
        self.df['loan_int_rate'] = numeric_imputer.fit_transform(self.df[['loan_int_rate']])
        
        # 处理异常值
        print("处理异常值...")
        def handle_outliers(df, column):
            Q1 = df[column].quantile(0.25)
            Q3 = df[column].quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
            
            df[column] = np.where(df[column] < lower_bound, lower_bound, df[column])
            df[column] = np.where(df[column] > upper_bound, upper_bound, df[column])
            return df
        
        self.df = handle_outliers(self.df, 'person_income')
        self.df = handle_outliers(self.df, 'loan_amnt')
        self.df = handle_outliers(self.df, 'person_emp_length')
        
        print("数据预处理完成")
    
    def feature_engineering(self):
        """特征工程"""
        print("\n=== 特征工程 ===")
        
        # 创建新特征
        self.df['debt_to_income'] = self.df['loan_amnt'] / self.df['person_income']
        self.df['age_group'] = pd.cut(self.df['person_age'], bins=[0, 25, 35, 45, 55, 100], 
                                     labels=['18-25', '26-35', '36-45', '46-55', '56+'])
        self.df['income_group'] = pd.qcut(self.df['person_income'], q=5, 
                                         labels=['Very Low', 'Low', 'Medium', 'High', 'Very High'])
        self.df['loan_to_income_ratio'] = self.df['loan_amnt'] / self.df['person_income']
        
        print("新特征创建完成")
        
        # 分类变量编码
        le = LabelEncoder()
        self.df['cb_person_default_on_file'] = le.fit_transform(self.df['cb_person_default_on_file'])
        
        grade_mapping = {'A': 1, 'B': 2, 'C': 3, 'D': 4, 'E': 5, 'F': 6, 'G': 7}
        self.df['loan_grade'] = self.df['loan_grade'].map(grade_mapping)
        
        # 独热编码
        categorical_cols = ['person_home_ownership', 'loan_intent', 'age_group', 'income_group']
        df_encoded = pd.get_dummies(self.df, columns=categorical_cols, drop_first=True)
        
        print(f"编码后数据形状: {df_encoded.shape}")
        
        # 准备特征和目标变量
        X = df_encoded.drop('loan_status', axis=1)
        y = df_encoded['loan_status']
        
        # 数据划分
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=0.3, random_state=42, stratify=y
        )
        
        print(f"训练集大小: {self.X_train.shape}")
        print(f"测试集大小: {self.X_test.shape}")
        print(f"训练集违约率: {self.y_train.mean()*100:.2f}%")
        print(f"测试集违约率: {self.y_test.mean()*100:.2f}%")
        
        # 标准化
        scaler = StandardScaler()
        numeric_cols = X.select_dtypes(include=[np.number]).columns
        
        self.X_train[numeric_cols] = scaler.fit_transform(self.X_train[numeric_cols])
        self.X_test[numeric_cols] = scaler.transform(self.X_test[numeric_cols])
        
        # 处理类别不平衡
        smote = SMOTE(random_state=42)
        self.X_train, self.y_train = smote.fit_resample(self.X_train, self.y_train)
        
        print("SMOTE后训练集类别分布:")
        print(pd.Series(self.y_train).value_counts())
    
    def train_models(self):
        """训练多个模型"""
        print("\n=== 模型训练 ===")
        
        models = {
            'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
            'Random Forest': RandomForestClassifier(random_state=42, n_estimators=100),
            'Gradient Boosting': GradientBoostingClassifier(random_state=42, n_estimators=100)
        }
        
        results = {}
        
        for name, model in models.items():
            print(f"\n训练 {name}...")
            
            # 训练模型
            model.fit(self.X_train, self.y_train)
            
            # 预测
            y_pred = model.predict(self.X_test)
            y_pred_proba = model.predict_proba(self.X_test)[:, 1]
            
            # 评估
            report = classification_report(self.y_test, y_pred, output_dict=True)
            auc_roc = roc_auc_score(self.y_test, y_pred_proba)
            
            results[name] = {
                'model': model,
                'accuracy': (y_pred == self.y_test).mean(),
                'precision': report['1']['precision'],
                'recall': report['1']['recall'],
                'f1_score': report['1']['f1-score'],
                'auc_roc': auc_roc,
                'predictions': y_pred,
                'probabilities': y_pred_proba
            }
            
            print(f"{name} - AUC-ROC: {auc_roc:.4f}")
        
        self.models = results
        
        # 选择最佳模型
        best_model_name = max(results.keys(), key=lambda x: results[x]['auc_roc'])
        self.best_model = results[best_model_name]['model']
        
        print(f"\n最佳模型: {best_model_name}")
        print(f"最佳AUC-ROC: {results[best_model_name]['auc_roc']:.4f}")
        
        # 特征重要性
        if hasattr(self.best_model, 'feature_importances_'):
            self.feature_importance = pd.DataFrame({
                'feature': self.X_train.columns,
                'importance': self.best_model.feature_importances_
            }).sort_values('importance', ascending=False)
            
            print("\n前10个最重要特征:")
            print(self.feature_importance.head(10))
        
        return results
    
    def create_risk_scorecard(self):
        """创建风险评分卡"""
        print("\n=== 风险评分卡开发 ===")
        
        # 获取预测概率
        probabilities = self.best_model.predict_proba(self.X_test)[:, 1]
        
        # 创建评分卡
        base_score = 600
        pdo = 20
        
        odds = probabilities / (1 - probabilities)
        scores = base_score + pdo * np.log(odds)
        
        # 标准化到300-850范围
        min_score = scores.min()
        max_score = scores.max()
        normalized_scores = 300 + (scores - min_score) / (max_score - min_score) * 550
        
        # 创建结果DataFrame
        score_results = pd.DataFrame({
            'actual_status': self.y_test,
            'predicted_probability': probabilities,
            'risk_score': normalized_scores
        })
        
        # 分析风险等级
        def analyze_risk_levels(score_results):
            risk_levels = []
            score_thresholds = [300, 500, 600, 700, 800]
            
            for i in range(len(score_thresholds)-1):
                lower = score_thresholds[i]
                upper = score_thresholds[i+1]
                mask = (score_results['risk_score'] >= lower) & (score_results['risk_score'] < upper)
                subset = score_results[mask]
                
                if len(subset) > 0:
                    default_rate = subset['actual_status'].mean() * 100
                    count = len(subset)
                    risk_levels.append({
                        'Score_Range': f'{lower}-{upper}',
                        'Count': count,
                        'Default_Rate': default_rate,
                        'Risk_Level': ['Very Low', 'Low', 'Medium', 'High'][i]
                    })
            
            return pd.DataFrame(risk_levels)
        
        risk_analysis = analyze_risk_levels(score_results)
        print("风险等级分析:")
        print(risk_analysis)
        
        # 保存评分卡结果
        score_results.to_csv('risk_scorecard_results.csv', index=False)
        risk_analysis.to_csv('risk_level_analysis.csv', index=False)
        
        print("风险评分卡结果已保存")
        
        return score_results, risk_analysis
    
    def generate_report(self):
        """生成分析报告"""
        print("\n=== 生成分析报告 ===")
        
        # 模型性能比较
        comparison_data = []
        for name, result in self.models.items():
            comparison_data.append({
                'Model': name,
                'Accuracy': result['accuracy'],
                'Precision': result['precision'],
                'Recall': result['recall'],
                'F1-Score': result['f1_score'],
                'AUC-ROC': result['auc_roc']
            })
        
        comparison_df = pd.DataFrame(comparison_data)
        
        # 创建HTML报告
        html_report = f"""
        <html>
        <head>
            <title>信贷风险预测分析报告</title>
            <style>
                body {{ font-family: Arial, sans-serif; margin: 20px; }}
                h1 {{ color: #333; }}
                h2 {{ color: #666; }}
                table {{ border-collapse: collapse; width: 100%; margin: 20px 0; }}
                th, td {{ border: 1px solid #ddd; padding: 8px; text-align: left; }}
                th {{ background-color: #f2f2f2; }}
                .summary {{ background-color: #f9f9f9; padding: 15px; border-radius: 5px; }}
            </style>
        </head>
        <body>
            <h1>信贷风险预测分析报告</h1>
            
            <div class="summary">
                <h2>项目概述</h2>
                <p>数据集大小: {self.df.shape[0]} 条记录</p>
                <p>特征数量: {self.df.shape[1]-1} 个</p>
                <p>违约率: {self.df['loan_status'].mean()*100:.2f}%</p>
            </div>
            
            <h2>模型性能比较</h2>
            {comparison_df.to_html(index=False)}
            
            <h2>最佳模型特征重要性</h2>
            {self.feature_importance.head(10).to_html(index=False) if self.feature_importance is not None else '<p>无特征重要性数据</p>'}
            
            <h2>业务建议</h2>
            <ul>
                <li>基于风险评分卡建立自动化审批流程</li>
                <li>重点关注高风险客户（评分>700）的审核</li>
                <li>定期重新训练模型以适应市场变化</li>
                <li>收集更多特征数据以提高模型准确性</li>
            </ul>
        </body>
        </html>
        """
        
        with open('credit_risk_analysis_report.html', 'w', encoding='utf-8') as f:
            f.write(html_report)
        
        print("分析报告已保存为 credit_risk_analysis_report.html")
        
        # 保存模型性能比较
        comparison_df.to_csv('model_performance_comparison.csv', index=False)
        print("模型性能比较已保存为 model_performance_comparison.csv")

def main():
    """主函数"""
    print("开始信贷风险预测分析...")
    
    # 创建分析器实例
    analyzer = CreditRiskAnalyzer()
    
    # 执行分析流程
    analyzer.load_data()
    analyzer.data_quality_check()
    analyzer.exploratory_analysis()
    analyzer.preprocess_data()
    analyzer.feature_engineering()
    analyzer.train_models()
    analyzer.create_risk_scorecard()
    analyzer.generate_report()
    
    print("\n=== 分析完成 ===")
    print("生成的文件:")
    print("- loan_status_distribution.png")
    print("- numeric_features_distribution.png")
    print("- categorical_features_distribution.png")
    print("- correlation_heatmap.png")
    print("- risk_scorecard_results.csv")
    print("- risk_level_analysis.csv")
    print("- model_performance_comparison.csv")
    print("- credit_risk_analysis_report.html")

if __name__ == "__main__":
    main()