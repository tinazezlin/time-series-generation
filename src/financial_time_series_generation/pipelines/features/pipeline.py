from kedro.pipeline import Pipeline, node, pipeline
from .nodes import make_features, make_features_60

def create_pipeline(**kwargs) -> Pipeline:
    # Only for 255 tickers
# Whole
    make_features_orig = node( 
        func = make_features,
        inputs=["sliced_data_dict_20"],
        outputs= "orig_data_features",
        name= "make_features_orig_20"
    )
    # 255
    make_features_orig_filtered = node( 
        func = make_features,
        inputs=["sliced_data_dict_20", "params:filter_tickers_250" ],
        outputs= "orig_data_features_filtered",
        name= "make_features_orig_20_filtered"
    )

    # 160
    make_features_orig_filtered_160 = node( 
        func = make_features,
        inputs=["sliced_data_dict_20", "params:filter_tickers_160" ],
        outputs= "orig_data_features_filtered_160",
        name= "make_features_orig_20_filtered_160"
    )
    # Whole
    make_features_ts2g2_20 = node( 
        func = make_features,
        inputs=["ts2g2_synthetic_data_20"],
        outputs= "ts2g2_data_features",
        name= "make_features_ts2g2_20"
    )
    # 255
    make_features_ts2g2_20_filtered = node( 
        func = make_features,
        inputs=["ts2g2_synthetic_data_20", "params:filter_tickers_250"],
        outputs= "ts2g2_data_features_filtered",
        name= "make_features_ts2g2_20_filtered"
    )
    # 160
    make_features_ts2g2_20_filtered_160 = node( 
        func = make_features,
        inputs=["ts2g2_synthetic_data_20", "params:filter_tickers_160"],
        outputs= "ts2g2_data_features_filtered_160",
        name= "make_features_ts2g2_20_filtered_160"
    )
    # Whole
    make_features_ts2g2_horizontal_20 = node( 
        func = make_features,
        inputs=["ts2g2_horizontal_synthetic_data_20"],
        outputs= "ts2g2_horizontal_data_features",
        name= "make_features_ts2g2_horizontal_20"
    )
    # 255
    make_features_ts2g2_horizontal_20_filtered = node( 
        func = make_features,
        inputs=["ts2g2_horizontal_synthetic_data_20", "params:filter_tickers_250"],
        outputs= "ts2g2_horizontal_data_features_filtered",
        name= "make_features_ts2g2_horizontal_20_filtered"
    )

    # 160
    make_features_ts2g2_horizontal_20_filtered_160 = node( 
        func = make_features,
        inputs=["ts2g2_horizontal_synthetic_data_20", "params:filter_tickers_160"],
        outputs= "ts2g2_horizontal_data_features_filtered_160",
        name= "make_features_ts2g2_horizontal_20_filtered_160"
    )

    # MULTIGRAPHS
    # Whole
    make_features_ts2g2_multi_20 = node( 
        func = make_features,
        inputs=["ts2g2_visibility_multigraphs_synthetic_data_20"],
        outputs= "ts2g2_multigrphs_data_features",
        name= "make_features_ts2g2_multigraphs_20"
    )
    # 255
    make_features_ts2g2_multi_20_filtered = node( 
        func = make_features,
        inputs=["ts2g2_visibility_multigraphs_synthetic_data_20", "params:filter_tickers_250"],
        outputs= "ts2g2_multigraphs_data_features_filtered",
        name= "make_features_ts2g2_multigraphs_20_filtered"
    )
    # 160
    make_features_ts2g2_multi_20_filtered_160 = node( 
        func = make_features,
        inputs=["ts2g2_visibility_multigraphs_synthetic_data_20", "params:filter_tickers_160"],
        outputs= "ts2g2_multigraphs_data_features_filtered_160",
        name= "make_features_ts2g2_multigraphs_20_filtered_160"
    )

    # Whole 
    make_features_timegan = node( 
        func = make_features,
        inputs=["downsampled_timegan_synthetic_data"],
        outputs= "timegan_data_features",
        name= "make_features_timegan"
    )
    # 255
    make_features_timegan_filtered = node( 
        func = make_features,
        inputs=["downsampled_timegan_synthetic_data", "params:filter_tickers_250"],
        outputs= "timegan_data_features_filtered",
        name= "make_features_timegan_filtered"
    )
    
    # 255 + downsampled_similarity
    make_features_timegan_similarity_filtered = node( 
        func = make_features,
        inputs=["downsampled_similarity_timegan_synthetic_data", "params:filter_tickers_250"],
        outputs= "timegan_similarity_data_features_filtered",
        name= "make_features_similarity_timegan_filtered"
    )

    # 160
    make_features_timegan_filtered_160 = node( 
        func = make_features,
        inputs=["downsampled_timegan_synthetic_data", "params:filter_tickers_160"],
        outputs= "timegan_data_features_filtered_160",
        name= "make_features_timegan_filtered_160"
    )

    # 160
    make_features_timegan_filtered_whole_160 = node( 
        func = make_features,
        inputs=["timegan_synthetic_original_scale", "params:filter_tickers_160"],
        outputs= "timegan_data_features_filtered_whole_160",
        name= "make_features_timegan_filtered_whole_160"
    )
        # 160
    # NOTE: disabled. Depends on `timegan_synthetic_data_20_filtered`, which is
    # only produced by the DEPRECATED legacy TF1 subprocess path in
    # pipelines/pipeline.py (run_timegan(), requires an external TF1 env this
    # project no longer has). Its sole downstream consumer
    # (timegan_classification_scaled_node_160 in catboost_classification/pipeline.py)
    # is already commented out there - this node feeds nothing active, so it's
    # dead weight, not a real prerequisite. Left here (commented) rather than
    # deleted in case someone wants to revive the scaled-TimeGAN comparison later.
    # make_features_timegan_filtered_whole_scaled_160 = node(
    #     func = make_features,
    #     inputs=["timegan_synthetic_data_20_filtered", "params:filter_tickers_160"],
    #     outputs= "timegan_data_features_filtered_whole_scaled_160",
    #     name= "make_features_timegan_filtered_whole_scaled_160"
    # )

    # 160 + downsampled_similarity
    make_features_timegan_similarity_filtered_160 = node( 
        func = make_features,
        inputs=["downsampled_similarity_timegan_synthetic_data", "params:filter_tickers_160"],
        outputs= "timegan_similarity_data_features_filtered_160",
        name= "make_features_similarity_timegan_filtered_160"
    )

    #255
    make_features_cgan = node( 
        func = make_features,
        inputs=["cgan_synthetic_data_20_final"],
        outputs= "cgan_data_features",
        name= "make_features_cgan"
    )

    # 160
    make_features_cgan_filtered_160 = node( 
        func = make_features,
        inputs=["cgan_synthetic_data_20_final", "params:filter_tickers_160"],
        outputs= "cgan_data_features_filtered_160",
        name= "make_features_cgan_filtered_160"
    )

    # 255
    make_features_sts = node( 
        func = make_features,
        inputs=["sts_synthetic_data_20"],
        outputs= "sts_data_features",
        name= "make_features_sts"
    )

    # 160
    make_features_sts_filtered_160 = node( 
        func = make_features,
        inputs=["sts_synthetic_data_20", "params:filter_tickers_160"],
        outputs= "sts_data_features_filtered_160",
        name= "make_features_sts_filtered_160"
    )

    make_features_diffusionTS_160 = node( 
        func = make_features,
        inputs=["diffusionTS_synthetic_data_20_160", "params:filter_tickers_160"],
        outputs= "diffusionTS_data_features_160",
        name= "make_features_diffusionTS_160"
    )

    # 160
    make_features_diffusionTS_downsampled_160 = node( 
        func = make_features,
        inputs=["diffusionTS_synthetic_data_downsampled_20_160", "params:filter_tickers_160"],
        outputs= "diffusionTS_data_downsampled_features_160",
        name= "make_features_diffusionTS_downsampled_160"
    )
    
    # 160 + similarity downsampling
    make_features_diffusionTS_downsampled_similarity_160 = node( 
        func = make_features,
        inputs=["diffusionTS_synthetic_data_downsampled_similarity_20_160", "params:filter_tickers_160"],
        outputs= "diffusionTS_data_downsampled_similarity_features_160",
        name= "make_features_diffusionTS_downsampled_similarity_160"
    )
    
    # RANDOM
    make_features_random_20 = node( 
        func = make_features,
        inputs=["random_generated_dict_20"],
        outputs= "random_data_features_20",
        name= "make_features_random_20"
    )
    
    # 255
    make_features_random_filtered = node( 
        func = make_features,
        inputs=["random_generated_dict_20",  "params:filter_tickers_250"],
        outputs= "random_data_features_filtered",
        name= "make_features_random_filtered"
    )

    # 160
    make_features_random_filtered_160 = node( 
        func = make_features,
        inputs=["random_generated_dict_20", "params:filter_tickers_160"],
        outputs= "random_data_features_filtered_160",
        name= "make_features_random_filtered_160"
    )
    
    # whole
        
    make_features_random_60 = node( 
        func = make_features_60,
        inputs=["random_generated_dict_60"],
        outputs= "random_data_features_60",
        name= "make_features_random_60"
    )

    # 255
    make_features_random_filtered_60 = node( 
        func = make_features_60,
        inputs=["random_generated_dict_60",  "params:filter_tickers_250"],
        outputs= "random_data_features_filtered_60",
        name= "make_features_random_filtered_60"
    )

    # 160
    make_features_random_filtered_160_60 = node( 
        func = make_features_60,
        inputs=["random_generated_dict_60", "params:filter_tickers_160"],
        outputs= "random_data_features_filtered_160_60",
        name= "make_features_random_filtered_160_60"
    )
    
    
    # =========== WINDOW SIZE 60 ==================================================
    
    make_features_orig_60 = node( 
        func = make_features_60,
        inputs=["sliced_data_dict_60"],
        outputs= "orig_data_features_60",
        name= "make_features_orig_60"
    )
    
    # 255
    make_features_orig_filtered_60 = node( 
        func = make_features_60,
        inputs=["sliced_data_dict_60", "params:filter_tickers_250" ],
        outputs= "orig_data_features_filtered_60",
        name= "make_features_orig_60_filtered"
    )

    # 160
    make_features_orig_filtered_160_60 = node( 
        func = make_features_60,
        inputs=["sliced_data_dict_60", "params:filter_tickers_160" ],
        outputs= "orig_data_features_filtered_160_60",
        name= "make_features_orig_60_filtered_160"
    )
    
    # whole
    make_features_ts2g2_60 = node( 
        func = make_features_60,
        inputs=["ts2g2_synthetic_data_60"],
        outputs= "ts2g2_data_features_60",
        name= "make_features_ts2g2_60"
    )
    
    # 255
    make_features_ts2g2_60_filtered = node( 
        func = make_features_60,
        inputs=["ts2g2_synthetic_data_60", "params:filter_tickers_250"],
        outputs= "ts2g2_data_features_filtered_60",
        name= "make_features_ts2g2_60_filtered"
    )
    # 160
    make_features_ts2g2_60_filtered_160 = node( 
        func = make_features_60,
        inputs=["ts2g2_synthetic_data_60", "params:filter_tickers_160"],
        outputs= "ts2g2_data_features_filtered_160_60",
        name= "make_features_ts2g2_60_filtered_160"
    )
    
    # whole
    make_features_ts2g2_horizontal_60 = node( 
        func = make_features_60,
        inputs=["ts2g2_horizontal_synthetic_data_60"],
        outputs= "ts2g2_horizontal_data_features_60",
        name= "make_features_ts2g2_horizontal_60"
    )
    
    # 255
    make_features_ts2g2_horizontal_60_filtered = node( 
        func = make_features_60,
        inputs=["ts2g2_horizontal_synthetic_data_60", "params:filter_tickers_250"],
        outputs= "ts2g2_horizontal_data_features_filtered_60",
        name= "make_features_ts2g2_horizontal_60_filtered"
    )

    # 160
    make_features_ts2g2_horizontal_60_filtered_160 = node(
        func = make_features_60,
        inputs=["ts2g2_horizontal_synthetic_data_60", "params:filter_tickers_160"],
        outputs= "ts2g2_horizontal_data_features_filtered_160_60",
        name= "make_features_ts2g2_horizontal_60_filtered_160"
    )

    # NVMG (multigraph) at window=60 - whole, mirrors ts2g2_60/ts2g2_horizontal_60
    # "whole" nodes used for the window=60 NVG/HVG/VRP comparison table.
    make_features_ts2g2_multi_60 = node(
        func = make_features_60,
        inputs=["ts2g2_visibility_multigraphs_synthetic_data_60"],
        outputs= "ts2g2_multigraphs_data_features_60",
        name= "make_features_ts2g2_multigraphs_60"
    )

    return Pipeline([make_features_orig,
                     make_features_orig_filtered,
                     make_features_orig_filtered_160,
                     make_features_ts2g2_20,
                     make_features_ts2g2_20_filtered,
                     make_features_ts2g2_20_filtered_160,
                     make_features_ts2g2_horizontal_20,
                     make_features_ts2g2_horizontal_20_filtered, 
                     make_features_ts2g2_horizontal_20_filtered_160,
                     make_features_ts2g2_multi_20,
                     make_features_ts2g2_multi_20_filtered,
                     make_features_ts2g2_multi_20_filtered_160,
                     make_features_timegan,
                     make_features_timegan_filtered,
                     make_features_timegan_similarity_filtered,
                     make_features_timegan_filtered_160,
                     make_features_timegan_filtered_whole_160,
                     make_features_timegan_similarity_filtered_160,
                     make_features_cgan,
                     make_features_cgan_filtered_160,
                     make_features_sts,
                     make_features_sts_filtered_160,
                     make_features_diffusionTS_160,
                     make_features_diffusionTS_downsampled_160,
                     make_features_diffusionTS_downsampled_similarity_160,
                     make_features_random_20,
                     make_features_random_filtered,
                     make_features_random_filtered_160,
                     make_features_random_60,
                     make_features_random_filtered_60,
                     make_features_random_filtered_160_60,
                     make_features_orig_60,
                     make_features_orig_filtered_60,
                     make_features_orig_filtered_160_60,
                     make_features_ts2g2_60,
                     make_features_ts2g2_60_filtered,
                     make_features_ts2g2_60_filtered_160,
                     make_features_ts2g2_horizontal_60,
                     make_features_ts2g2_horizontal_60_filtered,
                     make_features_ts2g2_horizontal_60_filtered_160,
                     make_features_ts2g2_multi_60
    ])