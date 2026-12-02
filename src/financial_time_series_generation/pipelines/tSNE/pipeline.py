from kedro.pipeline import Pipeline, node, pipeline
from .nodes import generate_tsne_plot, generate_tsne_plot_diffusionTS
from financial_time_series_generation.nodes.DiffusionTS_torch import extract_real_windows_diffusionts

def create_pipeline(**kwargs) -> Pipeline:
    # ============ ts2g2 method graphs to timeseries + tSNE plots =========================================================
    tsne_plot_node_sts = node(
        func=generate_tsne_plot,
        inputs=["sliced_data_20", "params:sts_synthetic_data_path", "params:sts_tsne_save_path_20"],  
        outputs=None,  # No need to return anything since it's just plotting
        name="sts_tsne_plot",
    )

    tsne_plot_node_timegan = node(
        func=generate_tsne_plot,
        inputs=["sliced_data_20", "params:timegan_synthetic_data_path", "params:timegan_tsne_save_path_20"],  
        outputs=None,  # No need to return anything since it's just plotting
        name="timegan_tsne_plot",
    )

    tsne_plot_node_cgan = node(
        func=generate_tsne_plot,
        inputs=["sliced_data_20", "params:cgan_synthetic_data_path", "params:cgan_tsne_save_path_20"],  
        outputs=None,  # No need to return anything since it's just plotting
        name="cgan_tsne_plot",
    )

    # diffusionTS_orig_data_20_160 was defined in the catalog but never
    # produced by any node anywhere in the codebase (an orphaned entry --
    # there's no record of how/if the original "orig" pickle was ever
    # generated). Rather than chase a lost file, derive it directly from
    # sliced_data_20 using the exact same real-window extraction logic
    # DiffusionTS was actually trained on (see extract_real_windows_diffusionts),
    # so the t-SNE "real" side is guaranteed consistent with training data.
    extract_diffusionTS_orig_node = node(
        func=extract_real_windows_diffusionts,
        inputs=["sliced_data_20", "params:window_size_20", "params:filter_tickers_160"],
        outputs="diffusionTS_orig_data_20_160",
        name="extract_diffusionTS_orig_data_20_160",
    )

    # Re-enabled: this node was disabled because its second input was wired to
    # params:diffusionTS_synthetic_data_path (a raw filepath *string*), but
    # generate_tsne_plot_diffusionTS() expects gen_dict to be an actual dict
    # of arrays, not a path -- a type mismatch that would have failed at
    # runtime. Fixed by pointing it at the diffusionTS_synthetic_data_downsampled_20_160
    # catalog entry instead (a pickle.PickleDataset, so Kedro loads it as the
    # dict object the function actually needs), matching how
    # diffusionTS_orig_data_20_160 is already correctly passed as a catalog
    # dataset rather than a params: path. Note: both dicts hold 2D (N, T)
    # arrays per ticker (not (N, T, D)); generate_tsne_plot_diffusionTS was
    # updated to handle this shape.
    tsne_plot_node_diffusionTS = node(
        func=generate_tsne_plot_diffusionTS,
        inputs=["diffusionTS_orig_data_20_160", "diffusionTS_synthetic_data_downsampled_20_160", "params:diffusionTS_tsne_save_path_20"],
        outputs=None,  # No need to return anything since it's just plotting
        name="diffusionTS_tsne_plot",
    )

    #tsne_plot_node_diffusionTS_whole = node(
     #   func=generate_tsne_plot_diffusionTS,
     #   inputs=["diffusionTS_orig_data_20_160", "diffusionTS_synthetic_data_20_160", "params:diffusionTS_tsne_save_path_20_whole"],  
     #   outputs=None,  # No need to return anything since it's just plotting
     #   name="diffusionTS_whole_tsne_plot",
    #)

    tsne_plot_node_ts2g2_20 = node(
        func=generate_tsne_plot,
        inputs=["sliced_data_20", "params:ts2g2_synthetic_data_path",  "params:ts2g2_tsne_save_path_20"],  
        outputs=None,  # No need to return anything since it's just plotting
        name="ts2g2_tsne_plot_20",
    )

    tsne_plot_node_ts2g2_60 = node(
        func=generate_tsne_plot,
        inputs=["sliced_data_60", "params:ts2g2_synthetic_data_path_60",  "params:ts2g2_tsne_save_path_60"],  
        outputs=None,  # No need to return anything since it's just plotting
        name="ts2g2_tsne_plot_60",
    )

    horizontal_tsne_plot_node_ts2g2_20 = node(
        func=generate_tsne_plot,
        inputs=["sliced_data_20", "params:ts2g2_horizontal_synthetic_data_path",  "params:ts2g2_horizontal_tsne_save_path_20"],  
        outputs=None,  # No need to return anything since it's just plotting
        name="ts2g2_horizontal_tsne_plot_20",
    )

    horizontal_tsne_plot_node_ts2g2_60 = node(
        func=generate_tsne_plot,
        inputs=["sliced_data_60", "params:ts2g2_horizontal_synthetic_data_path_60",  "params:ts2g2_horizontal_tsne_save_path_60"],  
        outputs=None,  # No need to return anything since it's just plotting
        name="ts2g2_horizontal_tsne_plot_60",
    )

    # ORDINAL PARTITION

   # ordinal_tsne_plot_node_ts2g2_20 = node(
   #     func=generate_tsne_plot,
   #     inputs=["sliced_data_20", "params:ts2g2_ordinal_synthetic_data_path",  "params:ts2g2_ordinal_tsne_save_path_20"],  
   #     outputs=None,  # No need to return anything since it's just plotting
   #     name="ts2g2_ordinal_tsne_plot_20",
   # )

    #ordinal_tsne_plot_node_ts2g2_60 = node(
    #    func=generate_tsne_plot,
    #    inputs=["sliced_data_60", "params:ts2g2_ordinal_synthetic_data_path_60",  "params:ts2g2_ordinal_tsne_save_path_60"],  
    #    outputs=None,  # No need to return anything since it's just plotting
    #    name="ts2g2_ordinal_tsne_plot_60",
    #)

    tsne_plot_node_ts2g2_multi_20 = node(
        func=generate_tsne_plot,
        inputs=["sliced_data_20", "params:ts2g2_multi_synthetic_data_path",  "params:ts2g2_multi_tsne_save_path_20"],  
        outputs=None,  # No need to return anything since it's just plotting
        name="ts2g2_multi_tsne_plot_20",
    )
    
    tsne_plot_node_random = node(
        func=generate_tsne_plot,
        inputs=["sliced_data_20", "params:random_synthetic_data_path", "params:random_tsne_save_path_20"],  
        outputs=None,  # No need to return anything since it's just plotting
        name="random_tsne_plot",
    )
    

    return Pipeline([tsne_plot_node_timegan,
                     tsne_plot_node_sts,
                     tsne_plot_node_cgan,
                     extract_diffusionTS_orig_node,
                     tsne_plot_node_diffusionTS,
                    # tsne_plot_node_diffusionTS_whole,
                     tsne_plot_node_ts2g2_20,
                     tsne_plot_node_ts2g2_60,
                     horizontal_tsne_plot_node_ts2g2_20,
                     horizontal_tsne_plot_node_ts2g2_60,
                     #ordinal_tsne_plot_node_ts2g2_20,
                     #ordinal_tsne_plot_node_ts2g2_60,
                     tsne_plot_node_ts2g2_multi_20,
                     tsne_plot_node_random
    ])