import os
import sys
import pandas as pd
import numpy as np
from src.exception import CustomException
import dill

from sklearn.metrics import r2_score
from sklearn.model_selection import GridSearchCV

def load_object(file_path):
    try:
        with open(file_path, 'rb') as file_obj:
            return dill.load(file_obj)

    except Exception as e:
        raise CustomException(e, sys)

def save_object(file_path,obj):
    try:
        dir_path=os.path.dirname(file_path)
        # take file path

        os.makedirs(dir_path,exist_ok=True)
        # make directory

        with open(file_path,'wb') as file_obj:
            dill.dump(obj,file_obj)
            # add obj in that folder

    except Exception as e:
        raise CustomException(e,sys)

def evaluate_model(X_train,y_train,X_test,y_test,models,params):
    try:
        report={}

        for key,val in models.items():
            i=0
            model=val
            param=params[key]

            gs=GridSearchCV(model,param,cv=3)
            gs.fit(X_train,y_train)
            # for hyper parameter tunning 

            model.set_params(**gs.best_params_)
            model.fit(X_train,y_train) # train model 

            y_train_pred=model.predict(X_train)
            y_test_pred=model.predict(X_test)

            r2_train=r2_score(y_train,y_train_pred)
            r2_test=r2_score(y_test,y_test_pred)

            report[key]=r2_test

        return report
    except Exception as e:
        raise CustomException(e,sys)
