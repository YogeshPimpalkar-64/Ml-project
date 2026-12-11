import sys
import os
from dataclasses import dataclass

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder,StandardScaler

from src.exception import CustomException
from src.logger import logging
from src.utils import save_object

@dataclass
class DataTransformationConfig:
    preprocessor_obj_file_path=os.path.join('artifacts','preprocessor.pkl')
    # create file in artifact folder

class DataTransformation:
    def __init__(self):
        self.data_transformation_config=DataTransformationConfig()
        # create obj of that class

    def get_data_transformer_obj(self):
        # this functn is responsible for tranformation of data 
        try:
            num_colm=['writing_score','reading_score']
            cat_colm=['gender','race_ethnicity','parental_level_of_education','lunch','test_preparation_course']

            num_pipeline=Pipeline(
                steps=[
                    ('inputer',SimpleImputer(strategy='median')), # handle missing val
                    ('StandardScaler',StandardScaler())
                ]
            )

            cat_pipeline=Pipeline(
                steps=[
                    ('inputer',SimpleImputer(strategy='most_frequent')), # handle missing val
                    ('OneHotEncoder',OneHotEncoder()),
                    ('StandardScaler',StandardScaler(with_mean=False))
                ]
            )
            logging.info("cat & num pipeline completed")

            preprocessor=ColumnTransformer( # combine two pipeline 
                [
                    ('num_pipeline',num_pipeline,num_colm),
                    ('cat_pipeline',cat_pipeline,cat_colm)
                ]
            )
            logging.info("cat & num pipeline combined into preprocessor")
            return preprocessor
    
        except Exception as e:
            raise CustomException(e,sys)

    def initiate_data_transformation(self,train_path,test_path):

        try:
            train_df=pd.read_csv(train_path)
            test_df=pd.read_csv(test_path)
            logging.info("Read train and test data")

            logging.info("obtaining preprocessor obj")

            preprocessor_obj=self.get_data_transformer_obj()
            # Create preprocessor object

            target_colm='math_score'
            #just like x_train & y_train
            input_feature_train_df=train_df.drop(columns=['math_score'],axis=1)
            target_feature_train_df=train_df['math_score']

            #just like x_test & y_test
            input_feature_test_df=test_df.drop(columns=['math_score'],axis=1)
            target_feature_test_df=test_df['math_score']

            logging.info('applying processor on data')

            input_feature_train_arr=preprocessor_obj.fit_transform(input_feature_train_df)
            input_feature_test_arr=preprocessor_obj.transform(input_feature_test_df)

            train_arr=np.c_[ # combine array column vise
                input_feature_train_arr,np.array(target_feature_train_df)
            ]

            test_arr=np.c_[ # combine array column vise
                input_feature_test_arr,np.array(target_feature_test_df)
            ]

            logging.info("Saved  preprocessor obj")

            save_object(
                file_path=self.data_transformation_config.preprocessor_obj_file_path,
                obj=preprocessor_obj
            )

            return(
                train_arr,test_arr,self.data_transformation_config.preprocessor_obj_file_path
            )
        

        except Exception as e:
            raise CustomException(e,sys)