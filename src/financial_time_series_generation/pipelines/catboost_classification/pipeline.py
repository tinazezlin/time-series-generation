from kedro.pipeline import Pipeline, node, pipeline
from .nodes import train_catboost

def create_pipeline(**kwargs) -> Pipeline:
    # Only for 255 tickers
    ts2g2_classification = node(
                func=train_catboost,
                inputs=["orig_data_features_filtered", "ts2g2_data_features_filtered" , "params:save_real_results"],  # We save also results for original data
                outputs="ts2g2_catboost_results",
                name="ts2g2_classification_node",
            )
    
    ts2g2_horizontal_classification = node(
                func=train_catboost,
                inputs=["orig_data_features_filtered", "ts2g2_horizontal_data_features_filtered" , "params:no_save_real_results"],  # We save also results for original data
                outputs="ts2g2_horizontal_catboost_results",
                name="ts2g2_horizontal_classification_node",
            )
    
    ts2g2_multi_classification = node(
                func=train_catboost,
                inputs=["orig_data_features_filtered", "ts2g2_multigraphs_data_features_filtered" , "params:no_save_real_results"],  # We save also results for original data
                outputs="ts2g2_multi_catboost_results",
                name="ts2g2_multi_classification_node",
            )
    
    timegan_classification = node(
                func=train_catboost,
                inputs=["orig_data_features_filtered", "timegan_data_features_filtered" , "params:no_save_real_results"],  # We dont save results for original data
                outputs="timegan_catboost_results",
                name="timegan_classification_node",
            )
    
    cgan_classification = node(
                func=train_catboost,
                inputs=["orig_data_features_filtered", "cgan_data_features" , "params:no_save_real_results"],  # We dont save results for original data
                outputs="cgan_catboost_results",
                name="cgan_classification_node",
            )
    
    sts_classification = node(
                func=train_catboost,
                inputs=["orig_data_features_filtered", "sts_data_features" , "params:no_save_real_results"],  # We dont save results for original data
                outputs="sts_catboost_results",
                name="sts_classification_node",
            )
    return Pipeline([ts2g2_classification, 
                     ts2g2_horizontal_classification, 
                     ts2g2_multi_classification,
                     timegan_classification, 
                     cgan_classification,
                     sts_classification
    ])