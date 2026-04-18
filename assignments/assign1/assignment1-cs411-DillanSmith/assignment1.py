'''
cs411 - Assignment 1 - Dillan Smith 
'''
from numpy import cross
from sklearn import datasets
from sklearn.exceptions import DataDimensionalityWarning
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn import tree
from sklearn import metrics
from sklearn.metrics import roc_curve, roc_auc_score
from matplotlib import pyplot as plt
from sklearn.model_selection import cross_val_predict, GridSearchCV, cross_validate
import pandas as pd

'''
Task 1: Binary Classification

Do 10-fold cross-validation and report AUC of decision tree models trained with "entropy" as the induction criterion.
Compare the performance for the following three scenarios, show the results in a table.
    - Using the default min_samples_leaf parameter
    - Using some other value for min_samples_leaf of your choice  
    - Tuning min_sample_leaf parameter through internal cross-validation, use at least 5 values
Plot ROC curves obtained in the above three scenarios in the same graph.
'''
####################################################
############### BinaryClassification ###############
####################################################
# '''
# Dataset - ID: 1479 Title: hill-valley
data1 = datasets.fetch_openml(data_id=1479) 

defaultTree = DecisionTreeClassifier(criterion="entropy")
defaultTree.fit(data1.data, data1.target)
y_scores1 = cross_val_predict(defaultTree, data1.data, data1.target, method="predict_proba", cv=10)
# print(roc_auc_score(data1.target, y_scores1[:,1]))
auc1 = roc_auc_score(data1.target, y_scores1[:,1])

customTree = DecisionTreeClassifier(criterion="entropy", min_samples_leaf=3)
customTree.fit(data1.data, data1.target)
y_scores2 = cross_val_predict(customTree, data1.data, data1.target, method="predict_proba", cv=10)
# print(roc_auc_score(data1.target, y_scores2[:,1]))
auc2 = roc_auc_score(data1.target, y_scores2[:,1])

parameters = [{"min_samples_leaf": [2,4,6,8,10]}]
dtc = DecisionTreeClassifier(criterion="entropy")
tunedTree = GridSearchCV(dtc, parameters, scoring="roc_auc", cv=5)
tunedTree.fit(data1.data, data1.target)
y_scores3 = cross_val_predict(tunedTree, data1.data, data1.target, method="predict_proba", cv=10)
# print(roc_auc_score(data1.target, y_scores3[:,1]))
auc3 = roc_auc_score(data1.target, y_scores3[:,1])

# show AUC in a table
tableData = {
    'Tree':['Default', 'Custom', 'Tuned'],
    'AUC':[auc1, auc2, auc3]
}
table = pd.DataFrame(tableData)
print(table.to_string(index=False))

# plot ROC curves
fpr1, tpr1, _ = roc_curve(data1.target, y_scores1[:,1], pos_label='1')
fpr2, tpr2, _ = roc_curve(data1.target, y_scores2[:,1], pos_label='1')
fpr3, tpr3, _ = roc_curve(data1.target, y_scores3[:,1], pos_label='1')

plt.title("ROC Curves")
plt.xlabel('Hills')
plt.ylabel('Values')
plt.xlim(0,1)
plt.ylim(0,1)
plt.plot(fpr1,tpr1,label=f"Default Tree (AUC = {auc1:.3f})")
plt.plot(fpr2,tpr2,label=f"Custom Tree (AUC = {auc2:.3f})")
plt.plot(fpr3,tpr3,label=f"Tuned Tree (AUC = {auc3:.3f})")
plt.legend()
plt.show()
# '''

'''
Task 2: Regression

Do 10-fold cross-validation and report mean RMSE and mean R2 of regression tree models (mean over 10 folds).
Compare the performance for the following three scenarios, show the results in a table.
    - Using the default min_samples_leaf parameter
    - Using some other value for min_samples_leaf of your choice  
    - Tuning min_sample_leaf parameter through internal cross-validation, use at least 5 values
'''
####################################################
#################### Regression ####################
####################################################
# '''
# Dataset - ID: 46286  Title: communities_and_crime
data2 = datasets.fetch_openml(data_id=46286)

defaultDTR = DecisionTreeRegressor()
defaultDTR.fit(data2.data, data2.target)
scores_1 = cross_validate(defaultDTR, data2.data, data2.target, cv=10, scoring=["neg_root_mean_squared_error", "r2"])
rmse_1 = 0-scores_1["test_neg_root_mean_squared_error"]
r2_1 = scores_1["test_r2"]
# print(rmse_1.mean())
# print(r2_1.mean())

customDTR = DecisionTreeRegressor(min_samples_leaf=4)
customDTR.fit(data2.data, data2.target)
scores_2 = cross_validate(customDTR, data2.data, data2.target, cv=10, scoring=["neg_root_mean_squared_error", "r2"])
rmse_2 = 0-scores_2["test_neg_root_mean_squared_error"]
r2_2 = scores_2["test_r2"]
# print(rmse_2.mean())
# print(r2_2.mean())

p = [{"min_samples_leaf": [2,5,8,11,14]}]
dtr = DecisionTreeRegressor()
tunedDTR = GridSearchCV(dtr, p, scoring="neg_root_mean_squared_error", cv=5)
tunedDTR.fit(data2.data, data2.target)
scores_3 = cross_validate(tunedDTR, data2.data, data2.target, cv=10, scoring=["neg_root_mean_squared_error", "r2"])
rmse_3 = 0-scores_3["test_neg_root_mean_squared_error"]
r2_3 = scores_3["test_r2"]
# print(rmse_3.mean())
# print(r2_3.mean())

# show rmse & r2 in a table
regressionTableData = {
    'Tree':['Default', 'Custom', 'Tuned'],
    'rmse':[rmse_1.mean(), rmse_2.mean(), rmse_3.mean()],
    'r2':[r2_1.mean(), r2_2.mean(), r2_3.mean()],
}
regressionTable = pd.DataFrame(regressionTableData)
print(regressionTable.to_string(index=False))
# '''