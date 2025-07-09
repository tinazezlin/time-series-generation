from kedro.pipeline import Pipeline, node, pipeline
from .nodes import generate_tsne_plot, generate_tsne_plot_diffusionTS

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

   # tsne_plot_node_diffusionTS = node(
   #     func=generate_tsne_plot_diffusionTS,
   #     inputs=["diffusionTS_orig_data_20_160", "params:diffusionTS_synthetic_data_path", "params:diffusionTS_tsne_save_path_20"],  
   #     outputs=None,  # No need to return anything since it's just plotting
   #     name="diffusionTS_tsne_plot",
   # )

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
                    # tsne_plot_node_diffusionTS,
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