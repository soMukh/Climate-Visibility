import sys
import os
import pandas as pd
import numpy as np
from sklearn.metrics import r2_score
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.model_selection import GridSearchCV, train_test_split, ParameterGrid
from sklearn.tree import DecisionTreeRegressor
from dataclasses import dataclass

from src.constant import *
from src.cloud_storage.aws_syncer import S3Sync
from src.exception import VisibilityException
from src.logger import logging
from src.utils.main_utils import MainUtils

@dataclass
class ModelTrainerConfig:
    model_trainer_dir = os.path.join(artifact_folder, 'model_trainer')
    trained_model_path = os.path.join(model_trainer_dir, 'trained_model', "model.pkl")
    expected_accuracy = 0.45
    model_config_file_path = os.path.join('config', 'model.yaml')


class VisibilityModel:
    def __init__(self, preprocessing_object: object, trained_model_object: object):
        self.preprocessing_object = preprocessing_object
        self.trained_model_object = trained_model_object

    def predict(self, X: pd.DataFrame) -> pd.DataFrame:
        try:
            transformed_feature = self.preprocessing_object.transform(X)
            return self.trained_model_object.predict(transformed_feature)
        except Exception as e:
            raise VisibilityException(e, sys)

    def __repr__(self):
        return f"{type(self.trained_model_object).__name__}()"

    def __str__(self):
        return f"{type(self.trained_model_object).__name__}()"


class ModelTrainer:
    def __init__(self):
        self.model_trainer_config = ModelTrainerConfig()
        self.s3_sync = S3Sync()
        self.utils = MainUtils()

    def evaluate_models(self, x_train, y_train, x_test, y_test, models):
        try:
            report = {}
            for model_name, model in models.items():
                model.fit(x_train, y_train)
                y_test_pred = model.predict(x_test)
                test_score = r2_score(y_test, y_test_pred)
                report[model_name] = test_score
            return report
        except Exception as e:
            raise VisibilityException(e, sys)

    def finetune_best_model(self,
                            best_model_object: object,
                            best_model_name: str,
                            X_train,
                            y_train) -> object:
        try:
            model_config = self.utils.read_yaml_file(self.model_trainer_config.model_config_file_path)
            model_param_grid = model_config["model_selection"]["model"][best_model_name]["search_param_grid"]

            total_combinations = len(list(ParameterGrid(model_param_grid)))
            logging.info(f"Tuning {best_model_name} with {total_combinations} combinations using 3-fold CV (total fits = {total_combinations * 3})")

            grid_search = GridSearchCV(
                best_model_object,
                param_grid=model_param_grid,
                cv=3,
                n_jobs=-1,
                verbose=2  # Shows progress live
            )

            grid_search.fit(X_train, y_train)

            best_params = grid_search.best_params_
            logging.info(f"Best hyperparameters for {best_model_name}: {best_params}")

            # Apply best parameters to model
            finetuned_model = best_model_object.set_params(**best_params)

            return finetuned_model

        except Exception as e:
            raise VisibilityException(e, sys)


    def initiate_model_trainer(self, train_array, test_array, preprocessor_path):
        try:
            logging.info("Splitting training and testing input and target feature")

            x_train, y_train, x_test, y_test = (
                train_array[:, :-1],
                train_array[:, -1],
                test_array[:, :-1],
                test_array[:, -1],
            )

            models = {
                'Linear Regression': LinearRegression(),
                'Ridge Regression': Ridge(),
                'Lasso Regression': Lasso(),
                'Random Forest Regression': RandomForestRegressor(),
                'Gradient Boosting Regression': GradientBoostingRegressor(),
                'Decision Tree Regressor': DecisionTreeRegressor()
            }

            preprocessor = self.utils.load_object(file_path=preprocessor_path)

            logging.info("Evaluating baseline models...")
            model_report = self.evaluate_models(x_train, y_train, x_test, y_test, models)
            best_model_score = max(model_report.values())
            best_model_name = max(model_report, key=model_report.get)
            best_model = models[best_model_name]

            logging.info(f"Best baseline model: {best_model_name} with R² = {best_model_score}")

            best_model = self.finetune_best_model(
                best_model_name=best_model_name,
                best_model_object=best_model,
                X_train=x_train,
                y_train=y_train
            )

            best_model.fit(x_train, y_train)
            y_pred = best_model.predict(x_test)
            final_score = r2_score(y_test, y_pred)
            logging.info(f"Finetuned model R² on test data: {final_score}")

            threshold = self.model_trainer_config.expected_accuracy
            if final_score < threshold:
                raise Exception(f"No best model found with R² > {threshold}")

            logging.info("Saving the best model with preprocessing object...")
            custom_model = VisibilityModel(
                preprocessing_object=preprocessor,
                trained_model_object=best_model
            )

            os.makedirs(os.path.dirname(self.model_trainer_config.trained_model_path), exist_ok=True)

            self.utils.save_object(
                file_path=self.model_trainer_config.trained_model_path,
                obj=custom_model
            )
            folder_path = os.path.dirname(self.model_trainer_config.trained_model_path)
            logging.info(f"Model path to sync: {folder_path}")
            print(f"Model path to sync: {folder_path}")
            print("Directory content:", os.listdir(folder_path))

            self.s3_sync.sync_folder_to_s3(
                folder=os.path.dirname(self.model_trainer_config.trained_model_path),
                aws_buket_name=AWS_S3_BUCKET_NAME
            )

            return final_score

        except Exception as e:
            raise VisibilityException(e, sys)
