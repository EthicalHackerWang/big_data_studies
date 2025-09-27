import math
from collections import defaultdict
from typing import List, Dict, Any, Tuple

class NaiveBayes:
    """朴素贝叶斯分类器 - Python实现"""
    
    def __init__(self, alpha: float = 1.0):
        """
        初始化朴素贝叶斯分类器
        
        Args:
            alpha: 拉普拉斯平滑参数
        """
        self.alpha = alpha
        self.num_classes = 0
        self.num_features = 0
        self.classes = []
        self.class_priors = {}
        self.feature_probs = {}  # feature_probs[class][feature][value]
        self.feature_values = defaultdict(set)  # 每个特征的所有可能取值
        self.is_trained = False
    
    def fit(self, X: List[List[str]], y: List[str]) -> None:
        """
        训练朴素贝叶斯分类器
        
        Args:
            X: 特征矩阵，形状为 [n_samples, n_features]
            y: 标签向量，形状为 [n_samples]
        """
        if not X or not y:
            raise ValueError("训练数据不能为空")
        
        self.num_samples = len(X)
        self.num_features = len(X[0]) if X else 0
        
        # 获取所有类别
        self.classes = list(set(y))
        self.num_classes = len(self.classes)
        
        # 记录每个特征的所有可能取值
        for sample in X:
            for feature_idx, value in enumerate(sample):
                self.feature_values[feature_idx].add(value)
        
        # 统计每个类别的样本数
        class_counts = defaultdict(int)
        for label in y:
            class_counts[label] += 1
        
        # 计算先验概率（应用拉普拉斯平滑）
        for class_label in self.classes:
            self.class_priors[class_label] = (class_counts[class_label] + self.alpha) / \
                                           (self.num_samples + self.alpha * self.num_classes)
        
        # 初始化条件概率字典
        self.feature_probs = {}
        for class_label in self.classes:
            self.feature_probs[class_label] = {}
            for feature_idx in range(self.num_features):
                self.feature_probs[class_label][feature_idx] = {}
        
        # 计算条件概率
        for class_label in self.classes:
            # 获取属于当前类别的样本
            class_samples = [X[i] for i in range(self.num_samples) if y[i] == class_label]
            class_sample_count = len(class_samples)
            
            # 对每个特征计算条件概率
            for feature_idx in range(self.num_features):
                # 统计当前特征值在类别中的出现次数
                value_counts = defaultdict(int)
                for sample in class_samples:
                    value = sample[feature_idx]
                    value_counts[value] += 1
                
                # 计算条件概率（应用拉普拉斯平滑）
                num_unique_values = len(self.feature_values[feature_idx])
                for value in self.feature_values[feature_idx]:
                    count = value_counts[value]
                    self.feature_probs[class_label][feature_idx][value] = \
                        (count + self.alpha) / (class_sample_count + self.alpha * num_unique_values)
        
        self.is_trained = True
    
    def predict(self, X: List[List[str]]) -> List[str]:
        """
        预测样本的类别
        
        Args:
            X: 特征矩阵，形状为 [n_samples, n_features]
            
        Returns:
            预测的类别列表
        """
        if not self.is_trained:
            raise ValueError("模型尚未训练")
        
        predictions = []
        for sample in X:
            best_class = None
            max_log_prob = -float('inf')
            
            for class_label in self.classes:
                log_prob = math.log(self.class_priors[class_label])
                
                for feature_idx, value in enumerate(sample):
                    if value in self.feature_probs[class_label][feature_idx]:
                        log_prob += math.log(self.feature_probs[class_label][feature_idx][value])
                    else:
                        # 如果特征值在训练中未出现，使用极小概率
                        log_prob += math.log(1e-10)
                
                if log_prob > max_log_prob:
                    max_log_prob = log_prob
                    best_class = class_label
            
            predictions.append(best_class)
        
        return predictions
    
    def predict_proba(self, X: List[List[str]]) -> List[Dict[str, float]]:
        """
        预测样本属于每个类别的概率
        
        Args:
            X: 特征矩阵，形状为 [n_samples, n_features]
            
        Returns:
            每个样本的类别概率分布列表
        """
        if not self.is_trained:
            raise ValueError("模型尚未训练")
        
        probabilities = []
        for sample in X:
            log_probs = {}
            
            # 计算每个类别的对数概率
            for class_label in self.classes:
                log_prob = math.log(self.class_priors[class_label])
                
                for feature_idx, value in enumerate(sample):
                    if value in self.feature_probs[class_label][feature_idx]:
                        log_prob += math.log(self.feature_probs[class_label][feature_idx][value])
                    else:
                        log_prob += math.log(1e-10)
                
                log_probs[class_label] = log_prob
            
            # 使用softmax将对数概率转换为概率
            max_log_prob = max(log_probs.values())
            exp_probs = {cls: math.exp(log_prob - max_log_prob) 
                        for cls, log_prob in log_probs.items()}
            
            # 归一化
            sum_probs = sum(exp_probs.values())
            normalized_probs = {cls: prob / sum_probs for cls, prob in exp_probs.items()}
            
            probabilities.append(normalized_probs)
        
        return probabilities
    
    def score(self, X: List[List[str]], y: List[str]) -> float:
        """
        计算模型在测试集上的准确率
        
        Args:
            X: 特征矩阵
            y: 真实标签
            
        Returns:
            准确率
        """
        predictions = self.predict(X)
        correct = sum(1 for pred, true in zip(predictions, y) if pred == true)
        return correct / len(y)
    
    def get_model_info(self) -> Dict[str, Any]:
        """获取模型信息"""
        return {
            'num_classes': self.num_classes,
            'num_features': self.num_features,
            'classes': self.classes,
            'class_priors': self.class_priors,
            'is_trained': self.is_trained
        }


def main():
    """示例和使用说明"""
    print("朴素贝叶斯分类器 - Python实现\n")
    
    # 示例数据：天气预测（与C语言版本相同的数据）
    # 特征0: 天气(晴/阴/雨)
    # 特征1: 温度(热/适中/冷)
    # 特征2: 湿度(高/正常)
    # 标签: 是否进行户外活动(是/否)
    
    # 训练数据
    X_train = [
        ["晴", "热", "高"],    # 否
        ["晴", "热", "正常"],  # 否
        ["阴", "适中", "高"],  # 是
        ["雨", "冷", "高"],    # 否
        ["雨", "适中", "正常"], # 是
        ["阴", "冷", "正常"],  # 是
        ["晴", "适中", "高"],  # 是
        ["雨", "热", "正常"]   # 否
    ]
    
    y_train = ["否", "否", "是", "否", "是", "是", "是", "否"]
    
    # 创建并训练朴素贝叶斯分类器
    nb = NaiveBayes(alpha=1.0)
    nb.fit(X_train, y_train)
    
    print("模型训练完成!")
    model_info = nb.get_model_info()
    print(f"类别数量: {model_info['num_classes']}")
    print(f"特征数量: {model_info['num_features']}")
    
    print("\n先验概率:")
    for class_label, prior in nb.class_priors.items():
        print(f"P({class_label}) = {prior:.4f}")
    
    # 测试预测
    print("\n测试预测:")
    
    # 测试样本1: 晴, 适中, 正常 -> 应该预测为"是"
    test_sample1 = [["晴", "适中", "正常"]]
    prediction1 = nb.predict(test_sample1)[0]
    proba1 = nb.predict_proba(test_sample1)[0]
    
    print(f"样本{test_sample1[0]}: 预测类别='{prediction1}'")
    print("概率分布:", " ".join([f"P({cls})={prob:.4f}" for cls, prob in proba1.items()]))
    
    # 测试样本2: 雨, 热, 高湿 -> 应该预测为"否"
    test_sample2 = [["雨", "热", "高"]]
    prediction2 = nb.predict(test_sample2)[0]
    proba2 = nb.predict_proba(test_sample2)[0]
    
    print(f"样本{test_sample2[0]}: 预测类别='{prediction2}'")
    print("概率分布:", " ".join([f"P({cls})={prob:.4f}" for cls, prob in proba2.items()]))
    
    # 评估模型在训练集上的准确率
    print("\n训练集评估:")
    predictions = nb.predict(X_train)
    correct = 0
    for i, (true, pred) in enumerate(zip(y_train, predictions)):
        is_correct = true == pred
        if is_correct:
            correct += 1
        print(f"样本{i+1}: 真实={true}, 预测={pred} {'✓' if is_correct else '✗'}")
    
    accuracy = nb.score(X_train, y_train)
    print(f"准确率: {correct}/{len(y_train)} = {accuracy*100:.2f}%")
    
    # 显示详细的条件概率
    print("\n条件概率表:")
    for class_label in nb.classes:
        print(f"\n类别: {class_label}")
        for feature_idx in range(nb.num_features):
            print(f"  特征{feature_idx}:")
            for value, prob in nb.feature_probs[class_label][feature_idx].items():
                print(f"    P({value}|{class_label}) = {prob:.4f}")


if __name__ == "__main__":
    main()