#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
虚假新闻检测系统 - Web应用
作者：徐浩楠
学号：2200340238
"""

from flask import Flask, render_template, request, jsonify
import pickle
import jieba
import os
import sys
from datetime import datetime

# 设置编码
import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

app = Flask(__name__)

# 全局变量
detector = None

class FakeNewsDetector:
    """虚假新闻检测器"""
    
    def __init__(self, model_path='models/fake_news_detector.pkl'):
        """初始化检测器"""
        print(f"正在加载模型: {model_path}")
        
        with open(model_path, 'rb') as f:
            data = pickle.load(f)
            self.model = data['model']
            self.vectorizer = data['vectorizer']
            self.model_name = data.get('model_name', 'Unknown')
            self.train_date = data.get('train_date', 'Unknown')
        
        self.stopwords = self.load_stopwords()
        print(f"模型加载成功！模型: {self.model_name}, 训练日期: {self.train_date}")
    
    def load_stopwords(self):
        """加载停用词"""
        stopwords = set([
            '的', '了', '在', '是', '我', '有', '和', '就', '不', '人', '都', '一', '一个',
            '上', '也', '很', '到', '说', '要', '去', '你', '会', '着', '没有', '看', '好',
            '自己', '这', '那', '但是', '什么', '因为', '所以', '如果', '可以', '这个', '那个'
        ])
        return stopwords
    
    def preprocess_text(self, text):
        """文本预处理"""
        words = jieba.cut(text)
        filtered_words = [w for w in words if w not in self.stopwords and len(w) > 1]
        return ' '.join(filtered_words)
    
    def predict(self, text):
        """预测单条文本"""
        # 预处理
        processed_text = self.preprocess_text(text)
        # 特征提取
        features = self.vectorizer.transform([processed_text])
        # 预测
        prediction = self.model.predict(features)[0]
        probability = self.model.predict_proba(features)[0]
        
        return {
            'text': text,
            'prediction': '虚假新闻' if prediction == 1 else '真实新闻',
            'confidence': float(probability[prediction]),
            'probabilities': {
                '真实新闻': float(probability[0]),
                '虚假新闻': float(probability[1])
            },
            'model_name': self.model_name,
            'train_date': self.train_date
        }
    
    def get_feature_importance(self, text, top_n=10):
        """获取特征重要性"""
        processed_text = self.preprocess_text(text)
        features = self.vectorizer.transform([processed_text])
        
        # 获取特征名称和权重
        feature_names = self.vectorizer.get_feature_names_out()
        
        # 根据模型类型获取特征重要性
        if hasattr(self.model, 'coef_'):
            # 逻辑回归
            importance = self.model.coef_[0]
        elif hasattr(self.model, 'feature_importances_'):
            # 随机森林或梯度提升
            importance = self.model.feature_importances_
        else:
            return []
        
        # 获取非零特征
        non_zero_indices = features.nonzero()[1]
        feature_weights = []
        
        for idx in non_zero_indices:
            feature_weights.append({
                'feature': feature_names[idx],
                'weight': float(importance[idx]),
                'value': float(features[0, idx])
            })
        
        # 按权重绝对值排序
        feature_weights.sort(key=lambda x: abs(x['weight']), reverse=True)
        
        return feature_weights[:top_n]

def init_detector():
    """初始化检测器"""
    global detector
    if detector is None:
        model_path = 'models/fake_news_detector.pkl'
        if os.path.exists(model_path):
            detector = FakeNewsDetector(model_path)
        else:
            raise FileNotFoundError(f"模型文件不存在: {model_path}")
    return detector

@app.route('/')
def index():
    """主页"""
    return render_template('index.html')

@app.route('/detect', methods=['POST'])
def detect():
    """检测接口"""
    try:
        # 初始化检测器
        det = init_detector()
        
        # 获取文本
        data = request.get_json()
        text = data.get('text', '')
        
        if not text:
            return jsonify({'error': '请输入文本内容'}), 400
        
        # 预测
        result = det.predict(text)
        
        # 获取特征重要性
        try:
            feature_importance = det.get_feature_importance(text)
            result['feature_importance'] = feature_importance
        except:
            result['feature_importance'] = []
        
        return jsonify(result)
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/batch_detect', methods=['POST'])
def batch_detect():
    """批量检测接口"""
    try:
        # 初始化检测器
        det = init_detector()
        
        # 获取文本列表
        data = request.get_json()
        texts = data.get('texts', [])
        
        if not texts:
            return jsonify({'error': '请提供文本列表'}), 400
        
        # 批量预测
        results = []
        for text in texts:
            result = det.predict(text)
            results.append(result)
        
        return jsonify({'results': results})
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/model_info', methods=['GET'])
def model_info():
    """获取模型信息"""
    try:
        det = init_detector()
        info = {
            'model_name': det.model_name,
            'train_date': det.train_date,
            'vectorizer_type': 'TF-IDF',
            'features_count': len(det.vectorizer.get_feature_names_out())
        }
        return jsonify(info)
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/health', methods=['GET'])
def health():
    """健康检查"""
    return jsonify({'status': 'healthy', 'timestamp': datetime.now().isoformat()})

if __name__ == '__main__':
    print("="*60)
    print("虚假新闻检测系统 - Web应用")
    print("="*60)
    print("作者: 徐浩楠")
    print("学号: 2200340238")
    print("="*60)
    
    # 初始化检测器
    print("\n初始化检测器...")
    try:
        init_detector()
        print("检测器初始化成功！")
    except Exception as e:
        print(f"检测器初始化失败: {e}")
        sys.exit(1)
    
    # 启动Flask应用
    print("\n启动Web服务器...")
    print("访问地址: http://localhost:8080")
    print("按 Ctrl+C 停止服务器")
    print("="*60)
    
if __name__ == '__main__':
    app.run(host='0.0.0.0', port=int(os.environ.get('PORT', 8080)))