from kedro.pipeline import Pipeline, node, pipeline
from .nodes import make_features

def create_pipeline(**kwargs) -> Pipeline:
    # Only for 255 tickers
# Whole
    make_features_orig = node( 
        func = make_features,
        inputs=["sliced_data_dict_20", "params:make_features_false_filter.filter"],
        outputs= "orig_data_features",
        name= "make_features_orig_20"
    )
    # 255
    make_features_orig_filtered = node( 
        func = make_features,
        inputs=["sliced_data_dict_20", "params:make_features_true_filter.filter"],
        outputs= "orig_data_features_filtered",
        name= "make_features_orig_20_filtered"
    )
    # Whole
    make_features_ts2g2_20 = node( 
        func = make_features,
        inputs=["ts2g2_synthetic_data_20", "params:make_features_false_filter.filter"],
        outputs= "ts2g2_data_features",
        name= "make_features_ts2g2_20"
    )
    # 255
    make_features_ts2g2_20_filtered = node( 
        func = make_features,
        inputs=["ts2g2_synthetic_data_20", "params:make_features_true_filter.filter"],
        outputs= "ts2g2_data_features_filtered",
        name= "make_features_ts2g2_20_filtered"
    )
    # Whole
    make_features_ts2g2_horizontal_20 = node( 
        func = make_features,
        inputs=["ts2g2_horizontal_synthetic_data_20", "params:make_features_false_filter.filter"],
        outputs= "ts2g2_horizontal_data_features",
        name= "make_features_ts2g2_horizontal_20"
    )
    # 255
    make_features_ts2g2_horizontal_20_filtered = node( 
        func = make_features,
        inputs=["ts2g2_horizontal_synthetic_data_20", "params:make_features_true_filter.filter"],
        outputs= "ts2g2_horizontal_data_features_filtered",
        name= "make_features_ts2g2_horizontal_20_filtered"
    )

    # MULTIGRAPHS
    # Whole
    make_features_ts2g2_multi_20 = node( 
        func = make_features,
        inputs=["ts2g2_visibility_multigraphs_synthetic_data_20", "params:make_features_false_filter.filter"],
        outputs= "ts2g2_multigrphs_data_features",
        name= "make_features_ts2g2_multigraphs_20"
    )
    # 255
    make_features_ts2g2_multi_20_filtered = node( 
        func = make_features,
        inputs=["ts2g2_visibility_multigraphs_synthetic_data_20", "params:make_features_true_filter.filter"],
        outputs= "ts2g2_multigraphs_data_features_filtered",
        name= "make_features_ts2g2_multigraphs_20_filtered"
    )

    # Whole 
    make_features_timegan = node( 
        func = make_features,
        inputs=["downsampled_timegan_synthetic_data", "params:make_features_false_filter.filter"],
        outputs= "timegan_data_features",
        name= "make_features_timegan"
    )
    # 255
    make_features_timegan_filtered = node( 
        func = make_features,
        inputs=["downsampled_timegan_synthetic_data", "params:make_features_true_filter.filter"],
        outputs= "timegan_data_features_filtered",
        name= "make_features_timegan_filtered"
    )
    #255
    make_features_cgan = node( 
        func = make_features,
        inputs=["cgan_synthetic_data_20_final", "params:make_features_false_filter.filter"],
        outputs= "cgan_data_features",
        name= "make_features_cgan"
    )
    # 255
    make_features_sts = node( 
        func = make_features,
        inputs=["sts_synthetic_data_20", "params:make_features_false_filter.filter"],
        outputs= "sts_data_features",
        name= "make_features_sts"
    )
    return Pipeline([make_features_orig,
                     make_features_orig_filtered,
                     make_features_ts2g2_20,
                     make_features_ts2g2_20_filtered,
                     make_features_ts2g2_horizontal_20,
                     make_features_ts2g2_horizontal_20_filtered, 
                     make_features_ts2g2_multi_20,
                     make_features_ts2g2_multi_20_filtered,
                     make_features_timegan,
                     make_features_timegan_filtered,
                     make_features_cgan,
                     make_features_sts
    ])