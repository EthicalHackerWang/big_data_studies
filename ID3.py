from math import log

# 计算经验熵
def calcShannonEnt(dataSet):
    numEntries = len(dataSet)          
    labelCounts = {}                  

    for featVec in dataSet:                                     
        currentLabel = featVec[-1]
        if currentLabel not in labelCounts.keys():
            labelCounts[currentLabel] = 0
        labelCounts[currentLabel] += 1

    shannonEnt = 0.0
    for key in labelCounts:                                          
        prob = float(labelCounts[key]) / numEntries
        shannonEnt -= prob * log(prob, 2)

    return shannonEnt

# 划分数据集
def splitDataSet(dataSet, axis, value):
    retDataSet = [] 
    for featVec in dataSet:
        if featVec[axis] == value:
            reducedFeatVec = featVec[:axis]
            reducedFeatVec.extend(featVec[axis+1:])
            retDataSet.append(reducedFeatVec)
    return retDataSet

# 选择最优特征
def chooseBestFeatureToSplit(dataSet):
    numFeatures = len(dataSet[0]) - 1
    baseEntropy = calcShannonEnt(dataSet)
    bestInfoGain = 0.0
    bestFeature = -1

    for i in range(numFeatures):
        featList = [example[i] for example in dataSet]
        uniqueVals = set(featList)
        newEntropy = 0.0

        for value in uniqueVals:
            subDataSet = splitDataSet(dataSet, i, value)
            prob = len(subDataSet) / float(len(dataSet))
            newEntropy += prob * calcShannonEnt(subDataSet)

        infoGain = baseEntropy - newEntropy

        if (infoGain > bestInfoGain):
            bestInfoGain = infoGain
            bestFeature = i
    return bestFeature

# 创建测试数据集
def createDataSet():
    # 特征：年龄(青年/中年/老年)、有工作(是/否)、有自己的房子(是/否)、信贷情况(一般/好/非常好)
    # 类别：是否给予贷款(是/否)
    dataSet = [
        ['青年', '否', '否', '一般', '否'],
        ['青年', '否', '否', '好', '否'],
        ['青年', '是', '否', '好', '是'],
        ['青年', '是', '是', '一般', '是'],
        ['青年', '否', '否', '一般', '否'],
        ['中年', '否', '否', '一般', '否'],
        ['中年', '否', '否', '好', '否'],
        ['中年', '是', '是', '好', '是'],
        ['中年', '否', '是', '非常好', '是'],
        ['中年', '否', '是', '非常好', '是'],
        ['老年', '否', '是', '非常好', '是'],
        ['老年', '否', '是', '好', '是'],
        ['老年', '是', '否', '好', '是'],
        ['老年', '是', '否', '非常好', '是'],
        ['老年', '否', '否', '一般', '否']
    ]
    labels = ['年龄', '有工作', '有自己的房子', '信贷情况']
    return dataSet, labels

# 测试代码
if __name__ == '__main__':
    # 创建数据集
    dataSet, labels = createDataSet()
    print(f"\n特征标签：{labels}")
    print("数据集：")
    for i, data in enumerate(dataSet):
        print(f"{i+1:2d}. {data}")

    shannonEnt = calcShannonEnt(dataSet)
    print(f"\n数据集的香农熵：{shannonEnt:.4f}")    
    
    bestFeature = chooseBestFeatureToSplit(dataSet)
    print(f"最优特征索引：{bestFeature}")
    print(f"最优特征名称：{labels[bestFeature]}")
    
    print(f"\n测试按最优特征 '{labels[bestFeature]}' 划分数据集：")
    if bestFeature != -1:
        featList = [example[bestFeature] for example in dataSet]
        uniqueVals = set(featList)
        print(f"特征 '{labels[bestFeature]}' 的取值：{uniqueVals}\n")
        
        for value in uniqueVals:
            subDataSet = splitDataSet(dataSet, bestFeature, value)
            subEntropy = calcShannonEnt(subDataSet)
            print(f"当 '{labels[bestFeature]}' = '{value}' 时，\n子集大小：{len(subDataSet)}，熵：{subEntropy:.4f}")
            print(f"子集数据：\n{subDataSet}\n")

          