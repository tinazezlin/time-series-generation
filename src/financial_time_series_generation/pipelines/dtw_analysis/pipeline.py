from kedro.pipeline import Pipeline, node, pipeline
from .nodes import compute_dtw_distances, plot_most_similar_dtw


def create_pipeline(**kwargs) -> Pipeline:

    dtw_distances = node(
            func=compute_dtw_distances,
            inputs="stock_data",
            outputs={"dtw_matrix": "dtw_distances", "dtw_pairs": "dtw_most_similar_pairs"},
            name="dtw_calculation_node",
    )

    plot_most_similar_node = node(
        func=plot_most_similar_dtw,
        inputs=["dtw_most_similar_pairs", "stock_data", "params:num_to_plot", "params:plot_output_path", 
                "params:annotations", "params:important_dates", "params:highlight_periods", "params:filtering_dtw"],
        outputs=None,
        name="plot_most_similar_dtw_node"
    )
    return Pipeline([dtw_distances, 
                     plot_most_similar_node
    ])