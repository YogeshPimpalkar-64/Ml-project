import os
import sys

from sklearn.ensemble import AdaBoostRegressor,GradientBoostingRegressor,RandomForestRegressor
from sklearn.linear_model import LinearRegression,Lasso,Ridge 
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor

from sklearn.metrics import r2_score,mean_absolute_error
from src.exception import CustomException 
from src.logger import logging 
from src.utils import save_object,evaluate_model

from dataclasses import dataclass

@dataclass
class model_trainer_config:
    trained_model_file_path=os.path.join('artifacts','model.pkl')
    # give path of file 

class model_trainer:
    def __init__(self):
        self.model_trainer_config=model_trainer_config() # call prev obj here 

    def initiate_model_training(self,train_arr,test_arr):
        try:
            logging.info('splitting training and test split data')
            X_train = train_arr[:, :-1]
            y_train = train_arr[:, -1]
            X_test = test_arr[:, :-1]
            y_test = test_arr[:, -1]

            models={
                "linear regression":LinearRegression(),
                "Lasso":Lasso(),
                "Ridge":Ridge(),
                "Decision Tree":DecisionTreeRegressor(),
                "Random forest Regressor":RandomForestRegressor(),
                "K-Neighbor Regressor":KNeighborsRegressor(),
                "AdaBoost Regressor":AdaBoostRegressor(),
                "Gradient Boosting":GradientBoostingRegressor()
            }
            params={
                    "linear regression":{},
                    "Lasso":{},
                    "Ridge":{},
                    "Decision Tree": {
                        'criterion':['squared_error', 'friedman_mse', 'absolute_error', 'poisson'],
                        # 'splitter':['best','random'],
                        # 'max_features':['sqrt','log2'],
                        },
                    "Random forest Regressor":{
                        # 'criterion':['squared_error', 'friedman_mse', 'absolute_error', 'poisson'],
                             
                        # 'max_features':['sqrt','log2',None],
                        'n_estimators': [8,16,32,64,128,256]
                        },
                    "K-Neighbor Regressor":{'n_neighbors':[5,7,9,11]},
                    "AdaBoost Regressor":{
                        'learning_rate':[.1,.01,0.5,.001],
                        # 'loss':['linear','square','exponential'],
                        'n_estimators': [8,16,32,64,128,256]
                    },
                    "Gradient Boosting":{
                        # 'loss':['squared_error', 'huber', 'absolute_error', 'quantile'],
                        'learning_rate':[.1,.01,.05,.001],
                        'subsample':[0.6,0.7,0.75,0.8,0.85,0.9],
                        # 'criterion':['squared_error', 'friedman_mse'],
                        # 'max_features':['auto','sqrt','log2'],
                        'n_estimators': [8,16,32,64,128,256]
                        }   
                }

            model_report:dict=evaluate_model(
                X_train=X_train,
                y_train=y_train,
                X_test=X_test,
                y_test=y_test,
                models=models,
                params=params
                ) # function that is present in utils and return dictionary

            best_model_score = max(model_report.values())

            #check if there are any good model
            if best_model_score<0.6:
                raise CustomException('no best model found',sys)
            logging.info('best model found')
            
            best_model_name=[
                model for model in model_report.keys()  if model_report[model]==best_model_score
                ]
            # get best scores and list of best models if they have same score 

            best_model=models[best_model_name[0]] # select first model 

            save_object(
                file_path=self.model_trainer_config.trained_model_file_path,
                obj=best_model
            )

            predicted=best_model.predict(X_test)
            r2=r2_score(y_test,predicted)
            return r2




        except Exception as e:
            raise CustomException(e,sys)
        