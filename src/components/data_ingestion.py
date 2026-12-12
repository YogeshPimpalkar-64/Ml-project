import os
import sys 

from src.exception import CustomException
from src.logger import logging
from src.components.data_transformation import DataTransformation,DataTransformationConfig
from src.components.model_trainer import model_trainer_config,model_trainer

import pandas as pd
from sklearn.model_selection import train_test_split
from dataclasses import dataclass

@dataclass  # decorator that automatically creates some methods for a class, such as __init__().
class DataIngestionConfig:
    train_data_path:str=os.path.join('artifacts','train.csv') # Location where training data will be saved.
    test_data_path:str=os.path.join('artifacts','test.csv') # Location where test data will be saved.
    raw_data_path:str=os.path.join('artifacts','raw.csv') # Location where raw data will be saved.
    # artifacts is a folder name where this file will be saved 

class DataIngestion:
    def __init__(self):
        self.ingestion_config=DataIngestionConfig()

    def initiate_data_ingestion(self):
        logging.info('enter data ingestion method / component')
        try:
            df=pd.read_csv('notebook/data/stud.csv')
            logging.info('read the data set as data frame')

            os.makedirs(os.path.dirname(self.ingestion_config.train_data_path),exist_ok=True)
            # to create directory if not exist .

            df.to_csv(self.ingestion_config.raw_data_path,index=False,header=True)
            # save to raw.csv

            logging.info('train test split initiated')

            train_set,test_set=train_test_split(df,test_size=0.3,random_state=42)

            train_set.to_csv(self.ingestion_config.train_data_path,index=False,header=True)
            # save to train.csv

            test_set.to_csv(self.ingestion_config.test_data_path,index=False,header=True)
            # save to train.csv

            logging.info("ingestion of data completed")

            return(
                self.ingestion_config.train_data_path,
                self.ingestion_config.test_data_path,
            )

        except Exception as e:
            raise CustomException(e,sys)

if __name__=='__main__':
    obj=DataIngestion()
    train_data,test_data=obj.initiate_data_ingestion()

    data_transformation=DataTransformation()
    train_arr,test_arr,_=data_transformation.initiate_data_transformation(train_data,test_data)

    ModelTrainer=model_trainer()
    print(ModelTrainer.initiate_model_training(train_arr,test_arr))
