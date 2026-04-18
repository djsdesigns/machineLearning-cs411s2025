'''
cs411 - Assignment 2 - Dillan Smith
Due: 4/9/25
'''
import pandas as pd
import numpy as np

from sklearn import datasets
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import cross_validate, GridSearchCV
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.dummy import DummyClassifier

from sklearn.ensemble import BaggingClassifier, AdaBoostClassifier, RandomForestClassifier, VotingClassifier

'''
Task 1: Methods vs. Their Homogeneous Ensembles

1.1. 
Evaluate the following classification methods on your dataset using 10-fold cross-validation, 
use accuracy as the evaluation metric.

> DecisionTreeClassifier in sklearn.tree
    - Tune min_samples_leaf
> KNearestNeighborsClassifier in sklearn.neighbors
    - Tune n_neighbors
> MultiNomialNB in sklearn.naive_bayes
> LogisticRegression in sklearn.linear_model
    - Note: In case you get a warning "TOTAL NO. of ITERATIONS REACHED LIMIT", 
      then give a high value to its max_iter parameter, e.g. LogisticRegression(max_iter=1000). 
      Its default value of 100 is often insufficient for many datasets.
> DummyClassifier from sklearn.dummy (as a baseline; it predicts the most frequent class)

1.2. 
Evaluate the bagged versions of each of the above methods (see how to do bagging in the slides).

1.3. 
Evaluate the boosted versions of each of the above methods (see how to do boosting (AdaBoost) in the slides).
'''
# TODO: Implement Task 1.1

# Dataset >> ID: 23, Title: cmc
data = datasets.fetch_openml(data_id=23)

# seperate features and target
features = data.data 
target = data.target

# Get categorical columns
categorical_cols = features.select_dtypes(include='category').columns.tolist()

# Preprocessing: One-hot encode categorical
ct = ColumnTransformer(transformers=[
    ('cat', OneHotEncoder(sparse_output=False, handle_unknown='ignore'), categorical_cols),
])

### DecisionTreeClassifier tunned with min_samples_leaf
leaf_sizes = [1, 5, 10, 20]
results_dt = {}

for leaf_size in leaf_sizes:
    dtc = Pipeline(steps=[
        ('preprocess', ct),
        ('model', DecisionTreeClassifier(min_samples_leaf=leaf_size, random_state=42))
    ])
    
    scores = cross_validate(dtc, features, target, cv=10, scoring='accuracy')
    results_dt[leaf_size] = scores["test_score"].mean()

# Show DecisionTree results in DataFrame
results_df_dt = pd.DataFrame(results_dt, index=['Mean Accuracy']).T
results_df_dt = results_df_dt.sort_values(by='Mean Accuracy', ascending=False)
print("Decision Tree Accuracy (10-fold CV):")
print(results_df_dt)

### KNearestNeighborsClassifier tunned with n_neighbors
n_neighbors_range = [1, 3, 5, 7, 10]
results_knn = {}

for n_neighbors in n_neighbors_range:
    knn = Pipeline(steps =[
        ('preprocess', ct),
        ('model', KNeighborsClassifier(n_neighbors=n_neighbors))
    ])

    scores = cross_validate(knn, features, target, cv=10, scoring='accuracy')
    results_knn[n_neighbors] = scores["test_score"].mean()

# Show KNearestNeighbor results
results_df_knn = pd.DataFrame(results_knn, index=['Mean Accuracy']).T
results_df_knn = results_df_knn.sort_values(by='Mean Accuracy', ascending=False)
print("\nK-Nearest-Neighbors Accuracy (10-fold CV):")
print(results_df_knn)

### MultiNominalNB
nb = Pipeline(steps=[
    ('preprocess', ct),
    ('model', MultinomialNB())
])

scores_nb = cross_validate(nb, features, target, cv=10, scoring='accuracy')
results_nb = {'MultinomialNB': scores_nb["test_score"].mean()}

# Show Naive Bayes results
results_df_nb = pd.DataFrame(results_nb, index=['Mean Accuracy']).T
print("\nNaive Bayes Accuracy (10-fold CV):")
print(results_df_nb)

### LogisticRegression w/ increased max_iter
lr = Pipeline(steps=[
    ('preprocess', ct),
    ('model', LogisticRegression(max_iter=1000, random_state=42))
])

scores_lr = cross_validate(lr, features, target, cv=10, scoring='accuracy')
results_lr = {'LogisticRegression': scores_lr["test_score"].mean()}

# Show Logistic Regression results
results_df_lr = pd.DataFrame(results_lr, index=['Mean Accuracy']).T
print("\nLogistic Regression Accuracy (10-fold CV):")
print(results_df_lr)

### DummyClassifier as a baseline
dummy = Pipeline(steps=[
    ('preprocess', ct),
    ('model', DummyClassifier(strategy='most_frequent'))
])

scores_dummy = cross_validate(dummy, features, target, cv=10, scoring='accuracy')
results_dummy = {'DummyClassifier': scores_dummy["test_score"].mean()}

# Show Dummy results
results_df_dummy = pd.DataFrame(results_dummy, index=['Mean Accuracy']).T
print("\nDummy Classifier Accuracy (10-fold CV):")
print(results_df_dummy)

# TODO: Implement Task 1.2

# Setup classifiers for GridSearchCV
classifiers = {
    'DecisionTree': DecisionTreeClassifier(random_state=42),
    'KNeighbors': KNeighborsClassifier(),
    'MultinomialNB': MultinomialNB(),
    'LogisticRegression': LogisticRegression(max_iter=1000, random_state=42),
    'DummyClassifier': DummyClassifier(strategy='most_frequent')
}

# Setup params for GridSearchCV
param_grids = {
    'DecisionTree': {'estimator__min_samples_leaf': [1, 5, 10, 20]},
    'KNeighbors': {'estimator__n_neighbors': [1, 3, 5, 7, 10]},
    'MultinomialNB': {},
    'LogisticRegression': {},
    'DummyClassifier': {}  # No parameters to tune for DummyClassifier
}

### Bagged Classifiers w/ GridSearchCV
results_bagged = {}
for clf_name, clf in classifiers.items():
    print(f"Bagging for {clf_name}...")

    # BaggingClassifier
    bagging_clf = BaggingClassifier(estimator=clf, random_state=42)

    # Setup GridSearchCV w/ bagging_clf
    grid_search = GridSearchCV(bagging_clf, param_grid=param_grids[clf_name], cv=10, scoring='accuracy')

    # Use grid_search
    grid_search.fit(features, target)

    # Store results
    results_bagged[clf_name] = {
        'Best Params': grid_search.best_params_,
        'Best Score': grid_search.best_score_
    }

# Show Bagged results
results_df_bagged = pd.DataFrame(results_bagged).T
print("\nBagged Classifier Grid Search Results:")
print(results_df_bagged)

# TODO: Implement Task 1.3

### Boosted Classifiers w/ GridSearchCV
results_boosted = {}
for clf_name, clf in classifiers.items():
    if clf_name == 'KNeighbors':  
        # Skip KNeighborsClassifier for boosting 
        # does not support sample_weight which AdaBoostClassifier requires
        print(f"Skip Boosting for {clf_name}...")
        continue
    print(f"Boosting for {clf_name}...")

    # AdaBoostClassifier
    boosted_clf = AdaBoostClassifier(estimator=clf, random_state=42)

    # Setup GridSearchCV w/ boosted_clf
    grid_search = GridSearchCV(boosted_clf, param_grid=param_grids[clf_name], cv=10, scoring='accuracy')

    # Use grid_search
    grid_search.fit(features, target)

    # Store results
    results_boosted[clf_name] = {
        'Best Params': grid_search.best_params_,
        'Best Score': grid_search.best_score_
    }

# Show Boosted results
results_df_boosted = pd.DataFrame(results_boosted).T
print("\nBoosted Classifier Grid Search Results:")
print(results_df_boosted)

'''
Task 2: Methods vs. Their Heterogeneous Ensemble

2.1. 
Besides the results of the five methods from 1.1, also obtain result of RandomForestClassifier in sklearn.ensemble

2.2. 
Create a voting ensemble the six methods and evaluate it (see how to create voting ensemble in the slides).
'''
# TODO: Implement Task 2.1

### RandomForestClassifer
rf = Pipeline(steps=[
    ('preprocess', ct),
    ('model', RandomForestClassifier(random_state=42))
])

scores_rf = cross_validate(rf, features, target, cv=10, scoring='accuracy')
results_rf = {'RandomForestClassifier': scores_rf["test_score"].mean()}

# Show Random Forest results
results_df_rf = pd.DataFrame(results_rf, index=['Mean Accuracy']).T
print("\nRandom Forest Classifier Accuracy (10-fold CV):")
print(results_df_rf)

# TODO: Implement Task 2.2

# Setup classifiers for VotingClassifier
voting_classifiers = [
    ('dt', dtc),
    ('knn', knn),
    ('nb', nb),
    ('lr', lr),
    ('dummy', dummy),
    ('rf', rf)
]

### VotingClassifier w/ all six methods
vc = VotingClassifier(estimators=voting_classifiers, voting='hard')

scores_voting = cross_validate(vc, features, target, cv=10, scoring='accuracy')
results_voting = {'VotingClassifier': scores_voting["test_score"].mean()}

# Show Voting results
results_df_voting = pd.DataFrame(results_voting, index=['Mean Accuracy']).T
print("\nVoting Classifier Accuracy (10-fold CV):")
print(results_df_voting)