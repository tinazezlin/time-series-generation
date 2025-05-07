from kedro.pipeline import Pipeline, node, pipeline
from .nodes import train_transformer

def create_pipeline(**kwargs) -> Pipeline:
    # ======================== TRANSFORMER CLASSIFICATIONS ===================================================
    ts2g2_transformer = node(
                func=train_transformer,
                inputs=["sliced_data_dict_20", "ts2g2_synthetic_data_20" , "params:make_features_true_filter.filter","params:save_real_results" ],  
                outputs="ts2g2_transformer_results",
                name="ts2g2_transformer_node",
            )
    timegan_transformer  = node(
                func=train_transformer,
                inputs=["sliced_data_dict_20", "downsampled_timegan_synthetic_data" , "params:make_features_true_filter.filter", "params:no_save_real_results"],  
                outputs="timegan_transformer_results",
                name="timegan_transformer_node",
            )
    
    cgan_transformer = node(
                func=train_transformer,
                inputs=["sliced_data_dict_20", "cgan_synthetic_data_20_final" , "params:make_features_true_filter.filter","params:no_save_real_results"],  
                outputs="cgan_transformer_results",
                name="cgan_transformer_node",
            )
    
    sts_transformer  = node(
                func=train_transformer,
                inputs=["sliced_data_dict_20", "sts_synthetic_data_20" , "params:make_features_true_filter.filter", "params:no_save_real_results"],  
                outputs="sts_transformer_results",
                name="sts_transformer_node",
            )


    return Pipeline([ts2g2_transformer,
                     timegan_transformer,
                     cgan_transformer,
                     sts_transformer
    ])