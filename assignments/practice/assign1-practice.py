from numpy import cross
from sklearn import datasets
from sklearn.exceptions import DataDimensionalityWarning
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn import tree
from sklearn import metrics
from sklearn.metrics import roc_curve, roc_auc_score
from matplotlib import pyplot as plt
from sklearn.model_selection import cross_val_predict, GridSearchCV, cross_validate

####################################################
############### BinaryClassification ###############
####################################################

### test data loaded ###
data = datasets.fetch_openml(data_id=1479) # hill-valley
# print(data.feature_names) 
# print(data.data)
# print(data.target)
#
# print(type(data.feature_names))
# print(type(data.data))
# print(type(data.target))

### make decision tree ###
# help(DecisionTreeClassifier) # see possible parameters
defaultTree = DecisionTreeClassifier(criterion="entropy")

defaultTree.fit(data.data, data.target) # train tree w/ fit using data features and target

# print(tree.export_text(defaultTree)) # print the tree in text

### evaluating predictions ###
predictions = defaultTree.predict(data.data)
# print(type(predictions))
# print(predictions)
# print(metrics.accuracy_score(data.target, predictions))
# print(metrics.f1_score(data.target, predictions, pos_label="1"))
# print(metrics.precision_score(data.target, predictions, pos_label="1"))
# print(metrics.recall_score(data.target, predictions, pos_label="1"))

pp = defaultTree.predict_proba(data.data)
# print(defaultTree.classes_) # show classes of dataset [0,1] -> [valley, hill]
# print(metrics.roc_auc_score(data.target, pp[:,1]))

### plot ROC curve ###
# fpr, tpr, th = roc_curve(data.target, pp[:,1], pos_label='1')
# # print(fpr)
# # print(tpr)

# plt.xlabel('valley')
# plt.ylabel('hill')
# plt.xlim(0,2)
# plt.ylim(0,2)
# plt.plot(fpr,tpr,label="Decision Tree")
# plt.legend()
# plt.show()

### Cross-Validation ###
customTree = DecisionTreeClassifier(criterion="entropy", min_samples_leaf=3)
y_scores = cross_val_predict(customTree, data.data, data.target, method="predict_proba", cv=10)
# print(y_scores.shape) 
# print(y_scores)
# print(roc_auc_score(data.target, y_scores[:,1]))

fpr, tpr, th = roc_curve(data.target, y_scores[:,1], pos_label='1')
# print(fpr)
# print(tpr)

plt.title("Custom Tree")
plt.xlabel('valley')
plt.ylabel('hill')
plt.xlim(0,1)
plt.ylim(0,1)
plt.plot(fpr,tpr,label="Decision Tree")
plt.legend()
plt.show()

### Parameter Tuning ###
parameters = [{"min_samples_leaf": [2,4,6,8,10]}]
dtc = DecisionTreeClassifier()
tunedTree = GridSearchCV(dtc, parameters, scoring="roc_auc", cv=5)
cv_result = cross_val_predict(tunedTree, data.data, data.target, cv=10, method="predict_proba")

fpr, tpr, th = roc_curve(data.target, cv_result[:,1], pos_label='1')
# print(fpr)
# print(tpr)

plt.title("Tuned Tree")
plt.xlabel('valley')
plt.ylabel('hill')
plt.xlim(0,1)
plt.ylim(0,1)
plt.plot(fpr,tpr,label="Decision Tree")
plt.legend()
plt.show()

### FOR LOOP for doing all trees at once ###
# trees = {
#     'Default Tree': defaultTree,
#     'Custom Tree': customTree,
#     'Tuned Tree': tunedTree,
# }

# # make ROC curve
# for label, t in trees.items(): 
#     t.fit(data1.data, data1.target)
#     y_scores = cross_val_predict(t, data1.data, data1.target, method="predict_proba", cv=10)
#     fpr, tpr, th = roc_curve(data1.target, y_scores[:,1], pos_label='1')
#     auc = roc_auc_score(data1.target, y_scores[:,1])
#     plt.plot(fpr, tpr, label=f'{label} (AUC = {auc:.2f})')

####################################################
#################### Regression ####################
####################################################

# Dataset - ID: 46286  Title: communities_and_crime
data2 = datasets.fetch_openml(data_id=46286)
dtr = DecisionTreeRegressor()
dtr.fit(data2.data, data2.target)

### Test on training data ###
p = dtr.predict(data2.data)
# print(metrics.root_mean_squared_error(data2.target, p))
# print(metrics.r2_score(data2.target, p))

### Cross-Validation w/ Regression ###

scores = cross_validate(dtr, data2.data, data2.target, cv=10, scoring=["neg_root_mean_squared_error", "r2"])
# print(scores)

rmse = 0-scores["test_neg_root_mean_squared_error"]
# print(rmse)
# print(rmse.mean())

r2 = scores["test_r2"]
print(r2)
print(r2.mean())