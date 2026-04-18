'''
cs411 - Assignment 3 - Dillan Smith
Due: 4/23/25

In this assignment you will build neural networks for regression and classification tasks using the Keras library.

Please start working on this assignment early to avoid last hour rush, 
it could take some time to install things as well as to train neural networks.

Setup:

1.  Please make sure you understand A3.pptx slides as covered in the class and
 that you can run the code from the slides.

2. Choose one regression dataset and one classification dataset (binary or multiclass). 
You can use the datasets from your previous assignments or find new ones.
'''
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn import datasets
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder

# Bug saying import tensorflow... cant be resolved, ignore warning w/ comments
from tensorflow.keras.models import Sequential # type: ignore 
from tensorflow.keras.layers import Input, Dense # type: ignore 

'''
Task 1 (Regression):

Create three different neural network architectures.

> The first architecture should have only one output node and no hidden node.

> Design the other two architectures by varying the number of hidden nodes and/or 
the number of hidden layers to make meaningful comparisons.

Use only input and dense layers. Divide the data into training, validation and 
test as in the slides. For each model, plot the training errors and validation 
errors with the number of epochs. For any model, if the training error has not 
plateaued then increase the number of epochs. If training error has plateaued 
but validation error has started increasing then note the number of epochs with 
the lowest validation error, then train it again with that many epochs. 
Test the trained model on the test data.
'''
# TODO: Implement Task 1
# '''
# Dataset - ID: 46286  Title: communities_and_crime
dataRegression = datasets.fetch_openml(data_id=46286)
df = dataRegression.frame # dataframe data + target
df = df.dropna() # Drop rows with missing values (prevent nan results)
xReg = df.drop(columns=["127"]) # features (Drop the target column)
yReg = df["127"]                # target

# Splitting Dataset: x = features y = targets
xr_train, xr_test, yr_train, yr_test = train_test_split(xReg,
yReg, test_size=0.2, random_state=42)

xr_tr, xr_val, yr_tr, yr_val = train_test_split(xr_train, yr_train,
test_size=0.2, random_state=42)

# Build neural network (nn) model ==================================
nn = Sequential()
nn.add(Input(shape=(xr_tr.shape[1],)))  # use use shape[1] === number of features 
nn.add(Dense(1))                        # first only one output node

nn.summary()

# Training the Model
nn.compile(optimizer="adam", loss="mse", metrics=["mse"])

history = nn.fit(xr_tr, yr_tr, epochs=200, validation_data=(xr_val, yr_val), verbose=2)
# history.history["mse"] -> stores training mse over all epochs
# history.history["val_mse"] -> stores validation mse over all epochs

# Plot results
plt.plot(history.history["mse"], label="Training")
plt.plot(history.history["val_mse"], label="Validation")
plt.xlabel("Epochs")
plt.ylabel("MSE")
plt.title("Reg Model 1: No Hidden Layer")
plt.legend()
plt.show()

# min validation error
print("Min Validation Error (Reg Model 1):")
print(min(history.history["val_mse"]))       

# epoch w/ min validation error
print("Epoch w/ Min Validation Error (Reg Model 1):")
print(np.argmin(history.history["val_mse"])) 

# Testing the model
print("nn.evaluate:")
mse1 = nn.evaluate(xr_test, yr_test, verbose=2)

print("yr_pred:")
yr_pred = nn.predict(xr_test, verbose=2)
# print(yr_pred)

# Build neural network (nn2) model 2 ==================================
nn2 = Sequential()
nn2.add(Input(shape=(xr_tr.shape[1],)))  # use use shape[1] === number of features 
nn2.add(Dense(32, activation="sigmoid")) # hidden layer 1
nn2.add(Dense(1))                        # output

nn2.summary()

nn2.compile(optimizer="adam", loss="mse", metrics=["mse"])

history2 = nn2.fit(xr_tr, yr_tr, epochs=200, validation_data=(xr_val, yr_val), verbose=2)

# Plot results
plt.plot(history2.history["mse"], label="Training")
plt.plot(history2.history["val_mse"], label="Validation")
plt.xlabel("Epochs")
plt.ylabel("MSE")
plt.title("Reg Model 2: One Hidden Layer (32)")
plt.legend()
plt.show()

print("Min Validation Error (Reg Model 2):")
print(min(history2.history["val_mse"]))       

print("Epoch w/ Min Validation Error (Reg Model 2):")
print(np.argmin(history2.history["val_mse"])) 

# Testing the model
print("nn2.evaluate:")
mse2 = nn2.evaluate(xr_test, yr_test, verbose=2)

print("yr_pred2:")
yr_pred2 = nn2.predict(xr_test, verbose=2)

# Build neural network (nn3) model 3 ==================================
nn3 = Sequential()
nn3.add(Input(shape=(xr_tr.shape[1],)))  # use use shape[1] === number of features 
nn3.add(Dense(32, activation="sigmoid")) # hidden layer 1
nn3.add(Dense(16, activation="sigmoid")) # hidden layer 2
nn3.add(Dense(1))                        # output

nn3.summary()

nn3.compile(optimizer="adam", loss="mse", metrics=["mse"])

history3 = nn3.fit(xr_tr, yr_tr, epochs=200, validation_data=(xr_val, yr_val), verbose=2)

# Plot results
plt.plot(history3.history["mse"], label="Training")
plt.plot(history3.history["val_mse"], label="Validation")
plt.xlabel("Epochs")
plt.ylabel("MSE")
plt.title("Reg Model 3: Two Hidden Layers (32 + 16)")
plt.legend()
plt.show()

print("Min Validation Error (Reg Model 3):")
print(min(history3.history["val_mse"]))       

print("Epoch w/ Min Validation Error (Reg Model 3):")
print(np.argmin(history3.history["val_mse"])) 

# Testing the model
print("nn3.evaluate:")
mse3 = nn3.evaluate(xr_test, yr_test, verbose=2)

print("yr_pred3:")
yr_pred3 = nn3.predict(xr_test, verbose=2)
# '''
'''
Task 2 (Classification):

Create three different neural network architectures.

> The first architecture should have only one hidden node.

> Design the other two architectures by varying the number of hidden nodes and/or 
the number of hidden layers to make meaningful comparisons.

Use only input and dense layers. Divide the data into training, validation and 
test as in the slides. For each model, plot the training accuracies and validation 
accuracies with the number of epochs. For any model, if the training accuracy has 
not plateaued then increase the number of epochs. If training accuracy has plateaued 
but validation accuracy has started decreasing then note the number of epochs with 
the highest validation accuracy, then train it again with that many epochs. 
Test the trained model on the test data.
'''
# TODO: Implement Task 2
# '''
# Dataset >> ID: 23, Title: cmc
dataClassification = datasets.fetch_openml(data_id=23)

# Clean up feature data (prevent errors)
xClf = dataClassification.data  # features
xClf = pd.get_dummies(xClf)     # One-hot encode any categorical features if needed
xClf = xClf.astype(float)       # Make sure everything is float

# one-hot encoding for target
enc = OneHotEncoder(sparse_output=False)
tmp = [[x] for x in dataClassification.target]  # list of one element lists
yClf = enc.fit_transform(tmp)                   # target 

# Splitting Dataset: x = features y = targets
xc_train, xc_test, yc_train, yc_test = train_test_split(xClf,
yClf, test_size=0.2, random_state=42)

xc_tr, xc_val, yc_tr, yc_val = train_test_split(xc_train, yc_train,
test_size=0.2, random_state=42)

# Build neural network (nnClf) model ==================================
nnClf = Sequential()
nnClf.add(Input(shape=(xc_tr.shape[1],)))   # use use shape[1] === number of features 
nnClf.add(Dense(1, activation="sigmoid"))   # hidden layer 1 node
nnClf.add(Dense(3, activation="softmax"))   # output (3), target has 3 values

nnClf.summary()

nnClf.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])

historyClf = nnClf.fit(xc_tr, yc_tr, epochs=200, validation_data=(xc_val, yc_val), verbose=2)

# Plot results
plt.plot(historyClf.history["accuracy"], label="Training")
plt.plot(historyClf.history["val_accuracy"], label="Validation")
plt.xlabel("Epochs")
plt.ylabel("Accuracy")
plt.title("Clf Model 1: One Hidden Node")
plt.legend()
plt.show()

print("Max Validation Accuracy (Clf Model 1):")
print(max(historyClf.history["val_accuracy"]))       

print("Epoch w/ Max Validation Accuracy (Clf Model 1):")
print(np.argmax(historyClf.history["val_accuracy"])) 

# Testing the model
print("nnClf.evaluate:")
acc1 = nnClf.evaluate(xc_test, yc_test, verbose=2)

print("yc_predClf:")
yc_predClf = nnClf.predict(xc_test, verbose=2)

# Build neural network (nnClf2) model 2 ==================================
nnClf2 = Sequential()
nnClf2.add(Input(shape=(xc_tr.shape[1],)))  
nnClf2.add(Dense(16, activation="sigmoid"))  # Hidden layer with more nodes
nnClf2.add(Dense(3, activation="softmax"))   # Output layer: 3 classes

nnClf2.summary()

nnClf2.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])

historyClf2 = nnClf2.fit(xc_tr, yc_tr, epochs=200, validation_data=(xc_val, yc_val), verbose=2)

# Plot results
plt.plot(historyClf2.history["accuracy"], label="Training")
plt.plot(historyClf2.history["val_accuracy"], label="Validation")
plt.xlabel("Epochs")
plt.ylabel("Accuracy")
plt.title("Clf Model 2: One Hidden Layer (16 nodes)")
plt.legend()
plt.show()

# Evaluation
print("Max Validation Accuracy (Clf Model 2):")
print(max(historyClf2.history["val_accuracy"]))       

print("Epoch w/ Max Validation Accuracy (Clf Model 2):")
print(np.argmax(historyClf2.history["val_accuracy"])) 

print("nnClf2.evaluate:")
acc2 = nnClf2.evaluate(xc_test, yc_test, verbose=2)

print("yc_predClf2:")
yc_predClf2 = nnClf2.predict(xc_test, verbose=2)

# Build neural network (nnClf3) model 3 ==================================
nnClf3 = Sequential()
nnClf3.add(Input(shape=(xc_tr.shape[1],)))  
nnClf3.add(Dense(32, activation="sigmoid"))  # Hidden layer 1
nnClf3.add(Dense(16, activation="sigmoid"))  # Hidden layer 2
nnClf3.add(Dense(3, activation="softmax"))   # Output layer: 3 classes

nnClf3.summary()

nnClf3.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])

historyClf3 = nnClf3.fit(xc_tr, yc_tr, epochs=200, validation_data=(xc_val, yc_val), verbose=2)

# Plot results
plt.plot(historyClf3.history["accuracy"], label="Training")
plt.plot(historyClf3.history["val_accuracy"], label="Validation")
plt.xlabel("Epochs")
plt.ylabel("Accuracy")
plt.title("Clf Model 3: Two Hidden Layers (32 + 16 nodes)")
plt.legend()
plt.show()

# Evaluation
print("Max Validation Accuracy (Clf Model 3):")
print(max(historyClf3.history["val_accuracy"]))       

print("Epoch w/ Max Validation Accuracy (Clf Model 3):")
print(np.argmax(historyClf3.history["val_accuracy"])) 

print("nnClf3.evaluate:")
acc3 = nnClf3.evaluate(xc_test, yc_test, verbose=2)

print("yc_predClf3:")
yc_predClf3 = nnClf3.predict(xc_test, verbose=2)
# '''

# EVALUATION TABLES
print("")
print("Regression Test Errors (MSE):")
print(f"Model 1 ------------- No Hidden Layer: {mse1[1]}")
print(f"Model 2 ------- One Hidden Layer (32): {mse2[1]}")
print(f"Model 3 - Two Hidden Layers (32 + 16): {mse3[1]}")
print("")
print("Classification Test Accuracies:")
print(f"Model 1 -------- One Hidden Layer (1): {acc1[1]}")
print(f"Model 2 ------- One Hidden Layer (16): {acc2[1]}")
print(f"Model 3 - Two Hidden Layers (32 + 16): {acc3[1]}")
