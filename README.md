# learning-models
This webpage contains four machine learning models: SVM, LR, RF, and XGBoost. 1-100 represents SVM, 101-200 represents LR, 201-300 represents RF, and 301-400 represents XGBoost.
#SVM
import numpy as np
from numpy import random
import pandas as pd
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import warnings
from sklearn.datasets import make_classification,make_circles,make_regression,load_iris
from sklearn.model_selection import train_test_split
import sklearn.neural_network as net
import sklearn.linear_model as LM
from scipy.stats import multivariate_normal
from sklearn.metrics import r2_score,mean_squared_error,classification_report
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn import svm
import os
from sklearn.metrics import roc_curve, auc, roc_auc_score, confusion_matrix
from sklearn.metrics import classification_report
from sklearn.svm import SVC

#First, handle the reading of the training sample data properly.
df = pd.read_csv('C:/Users/Desktop/train.csv', encoding='UTF-8') 
df.head()
df.lsp.value_counts()
y=df.lsp
y.head()
x = df.drop(['lsp', 'objectid', 'pointid'], axis=1) #Delete the useless columns and retain only the factors used for training.
x.head()
xtrain, ytrain = x, y  #All are used for training (no test set is divided).

#Tuning hyperparameters using GridSearchCV
svm_model = SVC(probability=True, random_state=42)
param_grid = {'C': [0.01,0.1, 1, 10, 100],  'gamma': ['scale', 'auto', 0.01, 0.1, 1],  'kernel': ['rbf']}   #The parameters can be adjusted. The fewer the parameters, the faster the speed.
grid_search = GridSearchCV(estimator=svm_model, param_grid=param_grid, cv=5,   n_jobs=-1,  verbose=2,   scoring='accuracy')
 grid_search.fit(xtrain, ytrain) 
print("Optimal parameters:", grid_search.best_params_)

#Make adjustments based on the obtained optimal parameters.
rfc=svm.SVC(C=10, kernel='rbf',  gamma=0.1,
            coef0=0, shrinking=True, probability=True, degree=3,
            tol=0.0001, cache_size=300, class_weight=None, verbose=False, max_iter=-1, decision_function_shape='ovr',
            break_ties=False, random_state=None)

 #Perform 5-fold cross-validation on the training set.
cv_scores = cross_val_score(rfc, xtrain, ytrain, cv=5, scoring='accuracy') 
print(f"Cross-validation accuracy rate：{cv_scores}")
print(f"Average accuracy rate：{cv_scores.mean():.4f}")
rfc = rfc.fit(xtrain,ytrain)    #Train the model with the training set data.

#Import test samples
new_test_data = pd.read_csv('C:/Users/Desktop/test.csv')
new_test_data.head()
new_test_data.lsp.value_counts()
y_new = new_test_data.lsp
x_new = new_test_data.drop(['lsp', 'objectid', 'pointid'], axis=1)
result = rfc.score(x_new,y_new) #Accuracy rate
result

#The ROC value of the test set
roc_auc_score(y_new, rfc.predict_proba(x_new)[:,1]) 

#Calculate the confusion matrix metrics (TP, FP, TN, FN)
y_pred_new = rfc.predict(x_new)           # Predicted category (0 or 1)
y_prob_new = rfc.predict_proba(x_new)[:, 1]  # Predicted probability (probability of the positive class)
tn, fp, fn, tp = confusion_matrix(y_new, y_pred_new).ravel()
print("Confusion matrix metrics:")
print(f"TP: {tp}")
print(f"FP: {fp}")
print(f"TN : {tn}")
print(f"FN: {fn}")

#save the ROC curve data.
fpr, tpr, thresholds = roc_curve(y_new, y_prob_new)  
roc_auc = roc_auc_score(y_new, y_prob_new)          
plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC(AUC = {roc_auc:.2f})')
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
plt.xlabel('FPR')
plt.ylabel('TPR')
plt.title('ROC')
plt.legend(loc="lower right")
plt.grid()
roc_data = pd.DataFrame({'FPR': fpr, 'TPR': tpr, 'Threshold': thresholds})
roc_data.to_csv('ROC.csv', index=False)

#Read all the data of the study area.
df1 = pd.read_csv('C:/Users/Desktop/all study area.csv', encoding='UTF-8')
df1.head()
quanqugailv = rfc.predict_proba(df1)[:,1]  #The model predicts the data for the entire region.
df4=pd.DataFrame(quanqugailv)
df4.to_csv('LSP.csv')







#LR
import numpy as np
import scipy
import pandas as pd

import matplotlib.pyplot as plt; plt.style.use('seaborn-v0_8')
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_curve, auc, roc_auc_score, confusion_matrix
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV

#First, handle the reading of the training sample data properly.
df = pd.read_csv('C:/Users/Desktop/train.csv', encoding='UTF-8') 
df.head()
df.lsp.value_counts()
y=df.lsp
y.head()
x = df.drop(['lsp', 'objectid', 'pointid'], axis=1) #Delete the useless columns and retain only the factors used for training.
x.head()
xtrain, ytrain = x, y  #All are used for training (no test set is divided).

#Tuning hyperparameters using GridSearchCV
lr_model = LogisticRegression(random_state=42, max_iter=1000) 
param_grid = {
    'C': [0.001, 0.01, 0.1, 1, 10, 100], 
    'tol': [0.0001, 0.01] }  #The parameters can be adjusted. The fewer the parameters, the faster the speed.
grid_search = GridSearchCV(estimator=lr_model, param_grid=param_grid, cv=5,   n_jobs=-1,  verbose=2,   scoring='accuracy')
 grid_search.fit(xtrain, ytrain) 
print("Optimal parameters:", grid_search.best_params_)

#Make adjustments based on the obtained optimal parameters.
rfc = LogisticRegression(C=0.1, tol=0.01)
decision_function_shape='ovr',
            break_ties=False, random_state=None)
#Perform 5-fold cross-validation on the training set.
cv_scores = cross_val_score(rfc, xtrain, ytrain, cv=5, scoring='accuracy') 
print(f"Cross-validation accuracy rate：{cv_scores}")
print(f"Average accuracy rate：{cv_scores.mean():.4f}")
rfc = rfc.fit(xtrain,ytrain)    #Train the model with the training set data.

#Import test samples
new_test_data = pd.read_csv('C:/Users/Desktop/test.csv')
new_test_data.head()
new_test_data.lsp.value_counts()
y_new = new_test_data.lsp
x_new = new_test_data.drop(['lsp', 'objectid', 'pointid'], axis=1)
result = rfc.score(x_new,y_new) #Accuracy rate
result

#The ROC value of the test set
roc_auc_score(y_new, rfc.predict_proba(x_new)[:,1]) 

#Calculate the confusion matrix metrics (TP, FP, TN, FN)
y_pred_new = rfc.predict(x_new)           # Predicted category (0 or 1)
y_prob_new = rfc.predict_proba(x_new)[:, 1]  # Predicted probability (probability of the positive class)
tn, fp, fn, tp = confusion_matrix(y_new, y_pred_new).ravel()
print("Confusion matrix metrics:")
print(f"TP: {tp}")
print(f"FP: {fp}")
print(f"TN : {tn}")
print(f"FN: {fn}")

#save the ROC curve data.
fpr, tpr, thresholds = roc_curve(y_new, y_prob_new)  
roc_auc = roc_auc_score(y_new, y_prob_new)          
plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC(AUC = {roc_auc:.2f})')
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
plt.xlabel('FPR')
plt.ylabel('TPR')
plt.title('ROC')
plt.legend(loc="lower right")
plt.grid()
roc_data = pd.DataFrame({'FPR': fpr, 'TPR': tpr, 'Threshold': thresholds})
roc_data.to_csv('ROC.csv', index=False)

#Read all the data of the study area.
df1 = pd.read_csv('C:/Users/Desktop/all study area.csv', encoding='UTF-8')
df1.head()
quanqugailv = rfc.predict_proba(df1)[:,1]  #The model predicts the data for the entire region.
df4=pd.DataFrame(quanqugailv)
df4.to_csv('LSP.csv')



















#RF
import numpy as np
import scipy
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.metrics import roc_curve, auc, roc_auc_score, confusion_matrix
import matplotlib.pyplot as plt

#First, handle the reading of the training sample data properly.
df = pd.read_csv('C:/Users/Desktop/train.csv', encoding='UTF-8') 
df.head()
df.lsp.value_counts()
y=df.lsp
y.head()
x = df.drop(['lsp', 'objectid', 'pointid'], axis=1) #Delete the useless columns and retain only the factors used for training.
x.head()
xtrain, ytrain = x, y  #All are used for training (no test set is divided).

#Tuning hyperparameters using GridSearchCV
lr_model = LogisticRegression(random_state=42, max_iter=1000) 
param_grid = {'n_estimators': [100, 200, 300, 400, 500, 600, 700, 800, 900, 1000],
              'max_depth': [1,2,3,4,5, 6,7,8,9,10,20,30],
              'min_samples_split': [1,2,3,4,5, 6,7,8,9,10]}     #The parameters can be adjusted. The fewer the parameters, the faster the speed.
grid_search = GridSearchCV(estimator=RandomForestClassifier(random_state=42), param_grid=param_grid, cv=5,   n_jobs=-1,  verbose=2,   scoring='accuracy')
 grid_search.fit(xtrain, ytrain) 
print("Optimal parameters:", grid_search.best_params_)

#Make adjustments based on the obtained optimal parameters.
rfc = RandomForestClassifier(max_depth=20, min_samples_split=2, n_estimators=200, min_samples_leaf=5,n_jobs=4)

#Perform 5-fold cross-validation on the training set.
cv_scores = cross_val_score(rfc, xtrain, ytrain, cv=5, scoring='accuracy') 
print(f"Cross-validation accuracy rate：{cv_scores}")
print(f"Average accuracy rate：{cv_scores.mean():.4f}")
rfc = rfc.fit(xtrain,ytrain)    #Train the model with the training set data.

#Import test samples
new_test_data = pd.read_csv('C:/Users/Desktop/test.csv')
new_test_data.head()
new_test_data.lsp.value_counts()
y_new = new_test_data.lsp
x_new = new_test_data.drop(['lsp', 'objectid', 'pointid'], axis=1)
result = rfc.score(x_new,y_new) #Accuracy rate
result

#The ROC value of the test set
roc_auc_score(y_new, rfc.predict_proba(x_new)[:,1]) 

#Calculate the confusion matrix metrics (TP, FP, TN, FN)
y_pred_new = rfc.predict(x_new)           # Predicted category (0 or 1)
y_prob_new = rfc.predict_proba(x_new)[:, 1]  # Predicted probability (probability of the positive class)
tn, fp, fn, tp = confusion_matrix(y_new, y_pred_new).ravel()
print("Confusion matrix metrics:")
print(f"TP: {tp}")
print(f"FP: {fp}")
print(f"TN : {tn}")
print(f"FN: {fn}")

#save the ROC curve data.
fpr, tpr, thresholds = roc_curve(y_new, y_prob_new)  
roc_auc = roc_auc_score(y_new, y_prob_new)          
plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC(AUC = {roc_auc:.2f})')
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
plt.xlabel('FPR')
plt.ylabel('TPR')
plt.title('ROC')
plt.legend(loc="lower right")
plt.grid()
roc_data = pd.DataFrame({'FPR': fpr, 'TPR': tpr, 'Threshold': thresholds})
roc_data.to_csv('ROC.csv', index=False)

#Read all the data of the study area.
df1 = pd.read_csv('C:/Users/Desktop/all study area.csv', encoding='UTF-8')
df1.head()
quanqugailv = rfc.predict_proba(df1)[:,1]  #The model predicts the data for the entire region.
df4=pd.DataFrame(quanqugailv)
df4.to_csv('LSP.csv')




















#XGB
import numpy as np
import pandas as pd
import seaborn as sns  
import matplotlib.pyplot as plt 
from sklearn.metrics import auc
from sklearn.metrics import roc_curve, auc, roc_auc_score, confusion_matrix
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
import xgboost
from xgboost import XGBClassifier

#First, handle the reading of the training sample data properly.
df = pd.read_csv('C:/Users/Desktop/train.csv', encoding='UTF-8') 
df.head()
df.lsp.value_counts()
y=df.lsp
y.head()
x = df.drop(['lsp', 'objectid', 'pointid'], axis=1) #Delete the useless columns and retain only the factors used for training.
x.head()
xtrain, ytrain = x, y  #All are used for training (no test set is divided).

#Tuning hyperparameters using GridSearchCV
xgb = XGBClassifier(random_state=42)
param_grid = {
    'n_estimators': [100, 200, 300, 400, 500, 600, 700, 800, 900, 1000],    
    'learning_rate': [0.01, 0.1, 0.2, 0.3, 0.4, 0.5], 
    'max_depth': [1,2,3,4,5, 6,7,8,9,10,20,30]}
#使用 GridSearchCV 进行超参数调优Tuning hyperparameters using GridSearchCV
grid_search = GridSearchCV(
    estimator=xgb,
    param_grid=param_grid,
    cv=5,               
    n_jobs=-1,         
    verbose=2,         
    scoring='accuracy' )
grid_search.fit(xtrain, ytrain) 
print("Optimal parameters:", grid_search.best_params_)

#Make adjustments based on the obtained optimal parameters.
rfc = XGBClassifier(n_estimators=500,learning_rate=0.3,gamma=3,max_depth=7) 

 #Perform 5-fold cross-validation on the training set.
cv_scores = cross_val_score(rfc, xtrain, ytrain, cv=5, scoring='accuracy') 
print(f"Cross-validation accuracy rate：{cv_scores}")
print(f"Average accuracy rate：{cv_scores.mean():.4f}")
rfc = rfc.fit(xtrain,ytrain)    #Train the model with the training set data.

#Import test samples
new_test_data = pd.read_csv('C:/Users/Desktop/test.csv')
new_test_data.head()
new_test_data.lsp.value_counts()
y_new = new_test_data.lsp
x_new = new_test_data.drop(['lsp', 'objectid', 'pointid'], axis=1)
result = rfc.score(x_new,y_new) #Accuracy rate
result

#The ROC value of the test set
roc_auc_score(y_new, rfc.predict_proba(x_new)[:,1]) 

#Calculate the confusion matrix metrics (TP, FP, TN, FN)
y_pred_new = rfc.predict(x_new)           # Predicted category (0 or 1)
y_prob_new = rfc.predict_proba(x_new)[:, 1]  # Predicted probability (probability of the positive class)
tn, fp, fn, tp = confusion_matrix(y_new, y_pred_new).ravel()
print("Confusion matrix metrics:")
print(f"TP: {tp}")
print(f"FP: {fp}")
print(f"TN : {tn}")
print(f"FN: {fn}")

#save the ROC curve data.
fpr, tpr, thresholds = roc_curve(y_new, y_prob_new)  
roc_auc = roc_auc_score(y_new, y_prob_new)          
plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC(AUC = {roc_auc:.2f})')
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
plt.xlabel('FPR')
plt.ylabel('TPR')
plt.title('ROC')
plt.legend(loc="lower right")
plt.grid()
roc_data = pd.DataFrame({'FPR': fpr, 'TPR': tpr, 'Threshold': thresholds})
roc_data.to_csv('ROC.csv', index=False)

#Read all the data of the study area.
df1 = pd.read_csv('C:/Users/Desktop/all study area.csv', encoding='UTF-8')
df1.head()
quanqugailv = rfc.predict_proba(df1)[:,1]  #The model predicts the data for the entire region.
df4=pd.DataFrame(quanqugailv)
df4.to_csv('LSP.csv')
