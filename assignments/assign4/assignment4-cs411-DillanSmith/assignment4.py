'''
cs411 - Assignment 4 - Dillan Smith
Due: 5/7/25
----------------------------------------------------------------------------
In this assignment you will do image classification using CNNs.

This assignment could take significant computational time to run, 
so please start working on this early and avoid last minute submission.

Setup:

1.  Please make sure you understand A4.pptx slides as covered in the class 
and that you can run the code from the slides.

2. Download the "Celebrity Faces Dataset" dataset as in the slides.

3. Choose any 5 celebrities of your choice (remove the remaining 12 folders).

4. Obtain a pre-trained model of your choice as explained in the slides.
'''
import matplotlib.pyplot as plt

# Bug saying import tensorflow... cant be resolved, ignore warning w/ comments
from tensorflow.keras.preprocessing import image_dataset_from_directory # type: ignore 

from tensorflow.keras.models import Sequential # type: ignore
from tensorflow.keras.layers import Input, Rescaling, Conv2D, Dense, Flatten, MaxPooling2D, Dropout # type: ignore

from keras.models import load_model # type: ignore

from tensorflow.keras.applications import EfficientNetV2B3 # type: ignore
from tensorflow.keras.layers import GlobalAveragePooling2D # type: ignore

from tensorflow.keras.models import Model # type: ignore

from tensorflow.keras.preprocessing.image import load_img, img_to_array # type: ignore

# TODO: Setup
'''
#---------------------------------------------------------------------------
# training set w/ 80% of data
training_set = image_dataset_from_directory("Celebrity Faces Dataset",
validation_split=0.2, subset="training", label_mode="categorical", seed=0,
image_size=(100,100))

print("PRINT TRAINING ELEMENT")
for e in training_set :
    print(e)
    a = input() # to pause

print("SHOW TRAINING ELEMENT")
for e in training_set :
    print(e[1][0])
    plt.imshow(e[0][0]/255)
    plt.show()
#---------------------------------------------------------------------------
# test set w/ rest of data (use same seed)
test_set = image_dataset_from_directory("Celebrity Faces Dataset", 
validation_split=0.2, subset="validation", label_mode="categorical", seed=0,
image_size=(100,100))
'''
'''
#---------------------------------------------------------------------------
# Build CNN - declare model m
m = Sequential()
m.add(Input((100,100,3)))                                   # input layer
m.add(Rescaling(1/255))                                     # rescaling layer
m.add(Conv2D(32, kernel_size=(3, 3), activation="relu"))    # convolutional layer
m.add(MaxPooling2D(pool_size=(2, 2)))                       # pooling layer
m.add(Conv2D(64, (3, 3), activation="relu"))                # more convo and pooling layers
m.add(MaxPooling2D(pool_size=(2, 2)))
m.add(Conv2D(64, (3, 3), activation="relu"))
m.add(MaxPooling2D(pool_size=(2, 2)))
m.add(Flatten())                                            # flatten before final dense layer
m.add(Dense(128, activation="relu"))                        # final dense layer
m.add(Dropout(0.2))                                         # dropout layer - avoids overfitting
m.add(Dense(5, activation="softmax"))                       # output layer - 5 = number of outputs (one for each celeb folder)
#---------------------------------------------------------------------------
# Setting CNN
print("SETTING CNN + SUMMARY")
m.compile(loss="categorical_crossentropy", metrics=["accuracy"])
m.summary()
#---------------------------------------------------------------------------
# Training CNN
history = m.fit(training_set, epochs=5, verbose=2)  # Have enough epochs so training accuracy plateaues
history = m.fit(training_set, epochs=5, verbose=2)  # Can run fit multiple times to continue training
#---------------------------------------------------------------------------
# Testing CNN
print("TEST CNN ACCURACY")
score = m.evaluate(test_set, verbose=2)     # test models accuracy on test data
print("Test accuracy:", round(score[1],3))
#---------------------------------------------------------------------------
# save and load models (dont have to train every time)
m.save("my_cnn1.keras")
'''
# print("LOAD OLD MODEL")
# old_model = load_model("my_cnn1.keras")
'''
#---------------------------------------------------------------------------
# Fine-Tune Pre-trained Model
print("TUNE PRE-TRAINED MODEL")
base_model = EfficientNetV2B3 (include_top=False)               # Do not include the top layer

x = base_model.output                                           # output layer of the base model
x = GlobalAveragePooling2D()(x)
x = Dense(1024, activation='relu')(x)
output_layer = Dense(5, activation="softmax")(x)

base_m = Model(inputs=base_model.input, outputs=output_layer)   # this is the model we will train

for layer in base_model.layers:                                 # prevent relearning weights
    layer.trainable = False
#---------------------------------------------------------------------------
# TODO: After this compile, train and evaluate like any other model
# compile
base_m.compile(loss="categorical_crossentropy", metrics=["accuracy"])
base_m.summary()

# train
history = base_m.fit(training_set, epochs=5, verbose=2)  # Have enough epochs so training accuracy plateaues
history = base_m.fit(training_set, epochs=5, verbose=2)  # Can run fit multiple times to continue training

# eval
print("EVALUATE PRE-TRAINED MODEL")
base_score = base_m.evaluate(test_set, verbose=2)     # test models accuracy on test data
print("Test accuracy:", round(base_score[1],3))

# save and load
base_m.save("base1.keras")
'''
# print("LOAD OLD BASE MODEL")
# old_base_model = load_model("base1.keras")
'''
#---------------------------------------------------------------------------
# Predicting Using CNN
print("PREDICT USING CNN")
image_file = "test.jpg"
img = load_img(image_file,target_size=(100,100))

# Change img to numpy array:
img_arr = img_to_array(img)
img_arr.shape
(100, 100, 3)
# See the image:
plt.imshow(img_arr.astype("uint8"))     # (or plt.imshow(img_arr/255))
plt.show()

img_cl = img_arr.reshape(1,100,100,3)       # predict takes bunch of example, we have one, so increase dimensions
# predict_score = m.predict(img_cl)         # predict
predict_score = old_model.predict(img_cl)   # predict w/ old_model

print("PREDICT SCORE")
print(predict_score.round(3))               # print predict_score
'''
#===========================================================================
#============================ ASSIGNMENT START =============================
#===========================================================================
'''
Task 1: Your own CNN architectures:

Build two different CNN architectures to make a meaningful comparison (for example, 
with and without pooling, with and without dropout, different image sizes, varying 
the number of filters or their sizes, etc.). Train each model till the training 
accuracy does not seem to improve over epochs and measure their accuracy on the test 
set. Save both the models in files.
'''
# TODO: Task 1

# CNN - Training + Test Sets
training_set = image_dataset_from_directory("Celebrity Faces Dataset", validation_split=0.2, subset="training", label_mode="categorical", seed=0, image_size=(100,100))
test_set = image_dataset_from_directory("Celebrity Faces Dataset", validation_split=0.2, subset="validation", label_mode="categorical", seed=0, image_size=(100,100))

# CNN 1 --------------------------------------------------------------------

# CNN 1 - Build
m1 = Sequential()
m1.add(Input((100,100,3)))                                   # input layer
m1.add(Rescaling(1/255))                                     # rescaling layer
m1.add(Conv2D(32, kernel_size=(3, 3), activation="relu"))    # convolutional layer
m1.add(MaxPooling2D(pool_size=(2, 2)))                       # pooling layer
m1.add(Conv2D(64, (3, 3), activation="relu"))                # more convo and pooling layers
m1.add(MaxPooling2D(pool_size=(2, 2)))
m1.add(Conv2D(64, (3, 3), activation="relu"))
m1.add(MaxPooling2D(pool_size=(2, 2)))
m1.add(Flatten())                                            # flatten before final dense layer
m1.add(Dense(128, activation="relu"))                        # final dense layer
m1.add(Dropout(0.2))                                         # dropout layer - avoids overfitting
m1.add(Dense(5, activation="softmax"))                       # output layer - 5 = number of outputs (one for each celeb folder)

# CNN 1 - Setting
print(">>> CNN 1 - Setting <<<")
m1.compile(loss="categorical_crossentropy", metrics=["accuracy"])
m1.summary()

# CNN 1 - Training
print(">>> CNN 1 - Training <<<")
history1 = m1.fit(training_set, epochs=30, verbose=2)

# CNN 1 - Accuracy over epochs graph
print(">>> CNN 1 - Accuracy graph <<<")
plt.plot(history1.history['accuracy'], label='Training Accuracy')
plt.title('CNN1 Model Accuracy Over Epochs')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.grid(True)
plt.show()

'''
# CNN 1 - Test
print(">>> CNN 1 - Test <<<")
score1 = m1.evaluate(test_set, verbose=2) 
print("Test accuracy:", round(score1[1],3))

# CNN 1 - Save
m1.save("cnn1.keras")
'''
# CNN 1 - Load
print(">>> CNN 1 - Load <<<")
m_cnn1 = load_model("cnn1.keras")

# CNN 1 - Test loaded CNN
print(">>> CNN 1 - Test <<<")
score1 = m_cnn1.evaluate(test_set, verbose=2) 
print("Test accuracy:", round(score1[1],3))


# CNN 2 --------------------------------------------------------------------

# CNN 2 - Build (Remove Dropout, 1 convolution Layer, 1 pooling Layer )
m2 = Sequential()
m2.add(Input((100,100,3)))                                   # input layer
m2.add(Rescaling(1/255))                                     # rescaling layer
m2.add(Conv2D(32, kernel_size=(3, 3), activation="relu"))    # convolutional layer
m2.add(MaxPooling2D(pool_size=(2, 2)))                       # pooling layer
m2.add(Conv2D(64, (3, 3), activation="relu"))                # more convo and pooling layers
m2.add(MaxPooling2D(pool_size=(2, 2)))
# m2.add(Conv2D(64, (3, 3), activation="relu"))
# m2.add(MaxPooling2D(pool_size=(2, 2)))
m2.add(Flatten())                                            # flatten before final dense layer
m2.add(Dense(128, activation="relu"))                        # final dense layer
# m2.add(Dropout(0.2))                                         # dropout layer - avoids overfitting
m2.add(Dense(5, activation="softmax"))                       # output layer - 5 = number of outputs (one for each celeb folder)

# CNN 2 - Setting
print(">>> CNN 2 - Setting <<<")
m2.compile(loss="categorical_crossentropy", metrics=["accuracy"])
m2.summary()

# CNN 2 - Training
print(">>> CNN 2 - Training <<<")
history2 = m2.fit(training_set, epochs=30, verbose=2)

# CNN 2 - Accuracy over epochs graph
print(">>> CNN 2 - Accuracy graph <<<")
plt.plot(history2.history['accuracy'], label='Training Accuracy')
plt.title('CNN2 Model Accuracy Over Epochs')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.grid(True)
plt.show()

'''
# CNN 2 - Test
print(">>> CNN 2 - Test <<<")
score2 = m2.evaluate(test_set, verbose=2) 
print("Test accuracy:", round(score2[1],3))

# CNN 2 - Save
m2.save("cnn2.keras")
'''
# CNN 2 - Load
print(">>> CNN 2 - Load <<<")
m_cnn2 = load_model("cnn2.keras")

# CNN 2 - Test loaded CNN
print(">>> CNN 2 - Test <<<")
score2 = m_cnn2.evaluate(test_set, verbose=2) 
print("Test accuracy:", round(score2[1],3))

# CNN - ACCURACY TABLE ------------------------------------------------------
print("MODEL: ACCURACY")
print("CNN 1:", round(score1[1],3))
print("CNN 2:", round(score2[1],3))

print("")
print("PAUSED: Continue on input...")
pause = input() # to pause

'''
Task 2: Fine-tuning a pre-trained CNN architecture:

Fine-tune a pre-trained architecture of your choice. Train the model till the training 
accuracy does not seem to improve over epochs and measure its  accuracy on the test set.
'''
# TODO: Task 2

# BASE (Pre-trained model) --------------------------------------------------

# BASE - get and fine-tune base model
base_model = EfficientNetV2B3 (include_top=False)               # Do not include the top layer
x = base_model.output                                           # output layer of the base model
x = GlobalAveragePooling2D()(x)
x = Dense(1024, activation='relu')(x)
output_layer = Dense(5, activation="softmax")(x)

base_m = Model(inputs=base_model.input, outputs=output_layer)   # model we will train

for layer in base_model.layers:                                 # prevent relearning weights
    layer.trainable = False

# BASE - Setting
print(">>> BASE - Setting <<<")
base_m.compile(loss="categorical_crossentropy", metrics=["accuracy"])
base_m.summary()

# BASE - Training
print(">>> BASE - Training <<<")
historyBase = base_m.fit(training_set, epochs=30, verbose=2)

# BASE - Accuracy over epochs graph
print(">>> BASE - Accuracy graph <<<")
plt.plot(historyBase.history['accuracy'], label='Training Accuracy')
plt.title('Base Model Accuracy Over Epochs')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.grid(True)
plt.show()

'''
# BASE - Test
print(">>> BASE - Test <<<")
base_score = base_m.evaluate(test_set, verbose=2)     # test models accuracy on test data
print("Test accuracy:", round(base_score[1],3))

# BASE - Save
base_m.save("baseModel.keras")
'''
# BASE - Load
print(">>> BASE - Load <<<")
m_base = load_model("baseModel.keras")

# BASE - Test loaded CNN
print(">>> BASE - Test <<<")
base_score = m_base.evaluate(test_set, verbose=2) 
print("Test accuracy:", round(base_score[1],3))

# BASE + BEST CNN - ACCURACY TABLE ------------------------------------------
print("MODEL: ACCURACY")
print("CNN 1:", round(score1[1],3))
print("BASE :", round(base_score[1],3))