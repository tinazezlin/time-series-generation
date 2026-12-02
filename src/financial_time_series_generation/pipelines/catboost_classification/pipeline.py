from kedro.pipeline import Pipeline, node, pipeline
from .nodes import train_catboost

def create_pipeline(**kwargs) -> Pipeline:
    # Only for 255 tickers
    ts2g2_classification = node(
                func=train_catboost,
                inputs=["orig_data_features_filtered", "ts2g2_data_features_filtered" , "params:results_path", "params:save_real_results"],  # We save also results for original data
                outputs="ts2g2_catboost_results",
                name="ts2g2_classification_node",
            )
    
    ts2g2_horizontal_classification = node(
                func=train_catboost,
                inputs=["orig_data_features_filtered", "ts2g2_horizontal_data_features_filtered" ,"params:results_path", "params:no_save_real_results"],  # We save also results for original data
                outputs="ts2g2_horizontal_catboost_results",
                name="ts2g2_horizontal_classification_node",
            )
    
    ts2g2_multi_classification = node(
                func=train_catboost,
                inputs=["orig_data_features_filtered", "ts2g2_multigraphs_data_features_filtered" , "params:results_path", "params:no_save_real_results"],  # We save also results for original data
                outputs="ts2g2_multi_catboost_results",
                name="ts2g2_multi_classification_node",
            )
    
    timegan_classification = node(
                func=train_catboost,
                inputs=["orig_data_features_filtered", "timegan_data_features_filtered" , "params:results_path", "params:no_save_real_results"],  # We dont save results for original data
                outputs="timegan_catboost_results",
                name="timegan_classification_node",
            )
    
    timegan_classification_similarity_ds = node(
            func=train_catboost,
            inputs=["orig_data_features_filtered", "timegan_similarity_data_features_filtered" , "params:results_path", "params:no_save_real_results"],  # We dont save results for original data
            outputs="timegan_similarity_ds_catboost_results",
            name="timegan_classification_similarity_ds_node",
        )

    
    cgan_classification = node(
                func=train_catboost,
                inputs=["orig_data_features_filtered", "cgan_data_features" ,"params:results_path",  "params:no_save_real_results"],  # We dont save results for original data
                outputs="cgan_catboost_results",
                name="cgan_classification_node",
            )
    
    sts_classification = node(
                func=train_catboost,
                inputs=["orig_data_features_filtered", "sts_data_features" , "params:results_path", "params:no_save_real_results"],  # We dont save results for original data
                outputs="sts_catboost_results",
                name="sts_classification_node",
            )

    # Only for 160 tickers
    ts2g2_classification_160 = node(
                func=train_catboost,
                inputs=["orig_data_features_filtered_160", "ts2g2_data_features_filtered_160" , "params:results_path_160", "params:save_real_results"],  # We save also results for original data
                outputs="ts2g2_catboost_results_160",
                name="ts2g2_classification_node_160",
            )
    
    ts2g2_horizontal_classification_160 = node(
                func=train_catboost,
                inputs=["orig_data_features_filtered_160", "ts2g2_horizontal_data_features_filtered_160" , "params:results_path_160", "params:no_save_real_results"],  # We save also results for original data
                outputs="ts2g2_horizontal_catboost_results_160",
                name="ts2g2_horizontal_classification_node_160",
            )
    
    ts2g2_multi_classification_160 = node(
                func=train_catboost,
                inputs=["orig_data_features_filtered_160", "ts2g2_multigraphs_data_features_filtered_160" , "params:results_path_160", "params:no_save_real_results"],  # We save also results for original data
                outputs="ts2g2_multi_catboost_results_160",
                name="ts2g2_multi_classification_node_160",
            )
    
    timegan_downsampled_classification_160 = node(
                func=train_catboost,
                inputs=["orig_data_features_filtered_160", "timegan_data_features_filtered_160" , "params:results_path_160", "params:no_save_real_results"],  # We dont save results for original data
                outputs="timegan_catboost_results_downsampled_160",
                name="timegan_downsampled_classification_node_160",
            )
    
    timegan_classification_similarity_ds_160 = node(
            func=train_catboost,
            inputs=["orig_data_features_filtered_160", "timegan_similarity_data_features_filtered_160" , "params:results_path_160", "params:no_save_real_results"],  # We dont save results for original data
            outputs="timegan_similarity_ds_catboost_results_160",
            name="timegan_classification_similarity_ds_160_node",
        )

    timegan_classification_160 = node(
            func=train_catboost,
            inputs=["orig_data_features_filtered_160", "timegan_data_features_filtered_whole_160" , "params:results_path_160", "params:no_save_real_results"],  # We dont save results for original data
            outputs="timegan_catboost_results_160",
            name="timegan_classification_node_160",
        )
    # Using scaled synthetic data (original timegan output)
   # timegan_classification_scaled_160 = node(
   #         func=train_catboost,
   ##         inputs=["orig_data_features_filtered_160", "timegan_data_features_filtered_whole_scaled_160" , "params:results_path_160", "params:no_save_real_results"],  # We dont save results for original data
    #        outputs="timegan_catboost_results_160",
    #        name="timegan_classification_scaled_node_160",
    #    )
    
    cgan_classification_160 = node(
                func=train_catboost,
                inputs=["orig_data_features_filtered_160", "cgan_data_features_filtered_160" , "params:results_path_160", "params:no_save_real_results"],  # We dont save results for original data
                outputs="cgan_catboost_results_160",
                name="cgan_classification_node_160",
            )
    
    sts_classification_160 = node(
                func=train_catboost,
                inputs=["orig_data_features_filtered_160", "sts_data_features_filtered_160" ,"params:results_path_160", "params:no_save_real_results"],  # We dont save results for original data
                outputs="sts_catboost_results_160",
                name="sts_classification_node_160",
            )
    
    diffusionTS_classification_160 = node(
                func=train_catboost,
                inputs=["orig_data_features_filtered_160", "diffusionTS_data_features_160" ,"params:results_path_160", "params:no_save_real_results"],  # We dont save results for original data
                outputs="diffusionTS_catboost_results_160",
                name="diffusionTS_classification_node_160",
            )
    
    diffusionTS_downsampled_classification_160 = node(
            func=train_catboost,
            inputs=["orig_data_features_filtered_160", "diffusionTS_data_downsampled_features_160" ,"params:results_path_160", "params:no_save_real_results"],  # We dont save results for original data
            outputs="diffusionTS_catboost_results_downsampled_160",
            name="diffusionTS_downsampled_classification_node_160",
        )
    
    diffusionTS_downsampled_similarity_classification_160 = node(
            func=train_catboost,
            inputs=["orig_data_features_filtered_160", "diffusionTS_data_downsampled_similarity_features_160" ,"params:results_path_160", "params:no_save_real_results"],  # We dont save results for original data
            outputs="diffusionTS_catboost_results_downsampled_similarity_160",
            name="diffusionTS_downsampled_similarity_classification_node_160",
        )
    
    # Random generator
    random_classification = node(
            func=train_catboost,
            inputs=["orig_data_features_filtered", "random_data_features_filtered" , "params:results_path", "params:no_save_real_results"],  
            outputs="random_catboost_results",
            name="random_classification_node",
        )
    
    random_classification_160 = node(
            func=train_catboost,
            inputs=["orig_data_features_filtered_160", "random_data_features_filtered_160" , "params:results_path_160", "params:no_save_real_results"],  
            outputs="random_catboost_results_160",
            name="random_classification_node_160",
        )
    
    random_classification_60 = node(
            func=train_catboost,
            inputs=["orig_data_features_filtered_60", "random_data_features_filtered_60" , "params:results_path_60", "params:no_save_real_results"],  
            outputs="random_catboost_results_60",
            name="random_classification_node_60",
        )
    
    random_classification_160_60 = node(
            func=train_catboost,
            inputs=["orig_data_features_filtered_160_60", "random_data_features_filtered_160_60" , "params:results_path_160_60", "params:no_save_real_results"],  
            outputs="random_catboost_results_160_60",
            name="random_classification_node_160_60",
        )
    
    # WINDOW SIZE 20
    
    # Whole dataset
    random_classification_20_whole = node(
            func=train_catboost,
            inputs=["orig_data_features", "random_data_features_20" , "params:results_path_whole_20", "params:no_save_real_results"],  
            outputs="random_catboost_results_20_whole",
            name="random_classification_node_20_whole",
        )
        
    ts2g2_classification_20_whole = node(
                func=train_catboost,
                inputs=["orig_data_features", "ts2g2_data_features" , "params:results_path_whole_20", "params:no_save_real_results"],  # We save also results for original data
                outputs="ts2g2_catboost_results_20_whole",
                name="ts2g2_classification_20_whole_node",
            )
    
    ts2g2_horizontal_classification_20_whole = node(
                func=train_catboost,
                inputs=["orig_data_features", "ts2g2_horizontal_data_features" ,"params:results_path_whole_20", "params:save_real_results"], 
                outputs="ts2g2_horizontal_catboost_results_20_whole",
                name="ts2g2_horizontal_classification_20_whole_node",
            )
    
    # WINDOW SIZE 60
    
    # Whole dataset
    random_classification_60_whole = node(
            func=train_catboost,
            inputs=["orig_data_features_60", "random_data_features_60" , "params:results_path_whole_60", "params:no_save_real_results"],  
            outputs="random_catboost_results_60_whole",
            name="random_classification_node_60_whole",
        )
        
    ts2g2_classification_60_whole = node(
                func=train_catboost,
                inputs=["orig_data_features_60", "ts2g2_data_features_60" , "params:results_path_whole_60", "params:no_save_real_results"],  # We save also results for original data
                outputs="ts2g2_catboost_results_60_whole",
                name="ts2g2_classification_60_whole_node",
            )
    
    ts2g2_horizontal_classification_60_whole = node(
                func=train_catboost,
                inputs=["orig_data_features_60", "ts2g2_horizontal_data_features_60" ,"params:results_path_whole_60", "params:save_real_results"],
                outputs="ts2g2_horizontal_catboost_results_60_whole",
                name="ts2g2_horizontal_classification_60_whole_node",
            )

    # NVMG at window=60. Note: unlike the NVG/HVG "_whole" nodes above (which run on
    # the full, unfiltered ticker universe), the multigraph features here are already
    # restricted to the 160-ticker selection upstream (create_multigraphs_fun hardcodes
    # that filter), so this is not a like-for-like "whole universe" comparison - it
    # mirrors how NVMG is reported everywhere else in the paper (160-ticker subset).
    ts2g2_multi_classification_60_whole = node(
                func=train_catboost,
                inputs=["orig_data_features_60", "ts2g2_multigraphs_data_features_60" , "params:results_path_whole_60", "params:no_save_real_results"],
                outputs="ts2g2_multi_catboost_results_60_whole",
                name="ts2g2_multi_classification_60_whole_node",
            )

    # Filtered
    ts2g2_classification_60 = node(
                func=train_catboost,
                inputs=["orig_data_features_filtered_60", "ts2g2_data_features_filtered_60" , "params:results_path_60", "params:no_save_real_results"],  # We save also results for original data
                outputs="ts2g2_catboost_results_60",
                name="ts2g2_classification_60_node",
            )
    
    ts2g2_horizontal_classification_60 = node(
                func=train_catboost,
                inputs=["orig_data_features_filtered_60", "ts2g2_horizontal_data_features_filtered_60" ,"params:results_path_60", "params:save_real_results"], 
                outputs="ts2g2_horizontal_catboost_results_60",
                name="ts2g2_horizontal_classification_60_node",
            )
    
    ts2g2_classification_160_60 = node(
                func=train_catboost,
                inputs=["orig_data_features_filtered_160_60", "ts2g2_data_features_filtered_160_60" , "params:results_path_160_60", "params:no_save_real_results"],  # We save also results for original data
                outputs="ts2g2_catboost_results_160_60",
                name="ts2g2_classification_node_160_60",
            )
    
    ts2g2_horizontal_classification_160_60 = node(
                func=train_catboost,
                inputs=["orig_data_features_filtered_160_60", "ts2g2_horizontal_data_features_filtered_160_60" , "params:results_path_160_60", "params:save_real_results"],  # We save also results for original data
                outputs="ts2g2_horizontal_catboost_results_160_60",
                name="ts2g2_horizontal_classification_node_160_60",
            )
    
    return Pipeline([ts2g2_classification, 
                     ts2g2_horizontal_classification, 
                     ts2g2_multi_classification,
                     timegan_classification, 
                     timegan_classification_similarity_ds,
                     cgan_classification,
                     sts_classification,
                     ts2g2_classification_160, 
                     ts2g2_horizontal_classification_160, 
                     ts2g2_multi_classification_160,
                     timegan_downsampled_classification_160, 
                     timegan_classification_160, 
                     timegan_classification_similarity_ds_160,
                 #    timegan_classification_scaled_160,
                     cgan_classification_160,
                     sts_classification_160,
                     diffusionTS_classification_160,
                     diffusionTS_downsampled_classification_160,
                     diffusionTS_downsampled_similarity_classification_160,
                     random_classification,
                     random_classification_160,
                     random_classification_60,
                     random_classification_160_60,
                     ts2g2_classification_60,
                     ts2g2_horizontal_classification_60,
                     ts2g2_classification_160_60,
                     ts2g2_horizontal_classification_160_60,
                     random_classification_60_whole,
                     ts2g2_classification_60_whole,
                     ts2g2_horizontal_classification_60_whole,
                     ts2g2_multi_classification_60_whole,
                     random_classification_20_whole,
                     ts2g2_classification_20_whole,
                     ts2g2_horizontal_classification_20_whole
    ])