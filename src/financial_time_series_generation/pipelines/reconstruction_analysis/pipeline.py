from kedro.pipeline import Pipeline, node, pipeline
from .nodes import evaluate_reconstruction_metrics, analyze_reconstruction_metrics, plot_worst_tickers, plot_all_worst_tickers_combined, detect_changepoints_node, plot_changepoints, analyze_changepoint_segments, analyze_price_scale_vs_synthetic_error, analyze_by_slices

def create_pipeline(**kwargs) -> Pipeline:

    evaluate_ts2g2_visibility_20 = node(
        func=evaluate_reconstruction_metrics,
        inputs=["sliced_data_20", "ts2g2_synthetic_data_20"],
        outputs="evaluation_metrics_visibility_20",
        name="evaluate_ts2g2_visibility_20_node",
    )
    
    analyse_evaluation_metrics_visibility_20 = node(
                func=analyze_reconstruction_metrics,
                inputs="evaluation_metrics_visibility_20",  # this is the output of your evaluation node
                outputs={
                    "summary_df": "metrics_visibility_20_summary",
                    "worst_dtw": "metrics_visibility_20_worst_dtw",
                    "worst_mae": "metrics_visibility_20_worst_mae",
                    "worst_mse": "metrics_visibility_20_worst_mse",
                    "worst_corr": "metrics_visibility_20_worst_corr",
                    "best_dtw": "metrics_visibility_20_best_dtw",
                    "best_mae": "metrics_visibility_20_best_mae",
                    "best_mse": "metrics_visibility_20_best_mse",
                    "best_corr": "metrics_visibility_20_best_corr",
                },
                name="analyze_reconstruction_metrics_visibility_20_node"
              #  kwargs={"top_n": 5, "plot": False},  # plot=False recommended for batch runs
            )
    plot_worst_tickets_visibility_20 = node(
            func=plot_worst_tickers,
           # inputs=["sliced_data_20", "ts2g2_synthetic_data_20", "params:worst_tickers", "params:segment_worst_tickers"],
            inputs=["sliced_data_20", "ts2g2_synthetic_data_20", "params:worst_tickers"],
            outputs=None,  # plotting node, no outputs
            name="plot_worst_tickers_visibility_20_node",
        )
    
    plot_best_tickets_visibility_20 = node(
            func=plot_worst_tickers,
           # inputs=["sliced_data_20", "ts2g2_synthetic_data_20", "params:worst_tickers", "params:segment_worst_tickers"],
            inputs=["sliced_data_20", "ts2g2_synthetic_data_20", "params:best_tickers"],
            outputs=None,  # plotting node, no outputs
            name="plot_best_tickers_visibility_20_node",
        )
    
    plot_worst_tickets_visibility_20_combined = node(
            func=plot_all_worst_tickers_combined,
           # inputs=["sliced_data_20", "ts2g2_synthetic_data_20", "params:worst_tickers", "params:segment_worst_tickers"],
            inputs=["sliced_data_20", "ts2g2_synthetic_data_20", "params:worst_tickers"],
            outputs=None,  # plotting node, no outputs
            name="plot_worst_tickers_visibility_20_combined_node",
        )
    
    plot_best_tickets_visibility_20_combined = node(
            func=plot_all_worst_tickers_combined,
           # inputs=["sliced_data_20", "ts2g2_synthetic_data_20", "params:worst_tickers", "params:segment_worst_tickers"],
            inputs=["sliced_data_20", "ts2g2_synthetic_data_20", "params:best_tickers", "params:path_best"],
            outputs=None,  # plotting node, no outputs
            name="plot_best_tickers_visibility_20_combined_node",
        )
    
    detect_changepoints_visibility_20_worst = node(
            func=detect_changepoints_node,
            inputs=["sliced_data_20", "params:worst_tickers"],
            outputs="changepoint_dates_visibility_20_worst",
            name="detect_changepoints_visibility_20_worst_node",
        )
    
    detect_changepoints_visibility_20_best = node(
            func=detect_changepoints_node,
            inputs=["sliced_data_20", "params:best_tickers"],
            outputs="changepoint_dates_visibility_20_best",
            name="detect_changepoints_visibility_20_best_node",
        )
    
    plot_changepoints_visibility_20_worst = node(
            func = plot_changepoints,
            inputs = ["sliced_data_20", "changepoint_dates_visibility_20_worst"],
            outputs = None,
            name = "plot_changepoints_visibility_20_worst_node"
    )
    
    plot_changepoints_visibility_20_best = node(
            func = plot_changepoints,
            inputs = ["sliced_data_20", "changepoint_dates_visibility_20_best", "params:path_best_cp"],
            outputs = None,
            name = "plot_changepoints_visibility_20_best_node"
    )
    
    analyse_changepoints_segments_visibility_20 = node(
            func=analyze_changepoint_segments,
            inputs=["sliced_data_20", "ts2g2_synthetic_data_20", "changepoint_dates_visibility_20_worst"],
            outputs="changepoint_segment_analysis_visibility_20",
            name="analyze_changepoint_segments_visibility_20_node",
        )
    
    analyse_changepoints_segments_visibility_20_best = node(
            func=analyze_changepoint_segments,
            inputs=["sliced_data_20", "ts2g2_synthetic_data_20", "changepoint_dates_visibility_20_best"],
            outputs="changepoint_segment_analysis_visibility_20_best",
            name="analyze_changepoint_segments_visibility_20_best_node",
        )
    
    analyze_price_scale_vs_synthetic_error_visibility_20 = node(
            func=analyze_price_scale_vs_synthetic_error,
            inputs=["sliced_data_20","changepoint_segment_analysis_visibility_20"],
            outputs="price_scale_vs_synth_error_visibility_20",
            name="analyze_price_scale_vs_synthetic_error_visibility_20_node"
        )
    
    analyze_price_scale_vs_synthetic_error_visibility_20_best = node(
            func=analyze_price_scale_vs_synthetic_error,
            inputs=["sliced_data_20","changepoint_segment_analysis_visibility_20_best"],
            outputs="price_scale_vs_synth_error_visibility_20_best",
            name="analyze_price_scale_vs_synthetic_error_visibility_20_best_node"
        )
    
    analyse_by_slices_visibility_20 = node(
            func=analyze_by_slices,
            inputs=["sliced_data_20", "ts2g2_synthetic_data_20", "params:worst_tickers"],
            outputs="synthetic_vs_original_analysis_by_slices",
            name="analyse_by_slices_visibility_20_node"
        )


    return Pipeline([evaluate_ts2g2_visibility_20,
                     analyse_evaluation_metrics_visibility_20,
                     plot_worst_tickets_visibility_20,
                     plot_best_tickets_visibility_20,
                     plot_worst_tickets_visibility_20_combined,
                     plot_best_tickets_visibility_20_combined,
                     detect_changepoints_visibility_20_worst,
                     detect_changepoints_visibility_20_best,
                     plot_changepoints_visibility_20_worst,
                     plot_changepoints_visibility_20_best,
                     analyse_changepoints_segments_visibility_20,
                     analyse_changepoints_segments_visibility_20_best,
                     analyze_price_scale_vs_synthetic_error_visibility_20,
                     analyze_price_scale_vs_synthetic_error_visibility_20_best,
                     analyse_by_slices_visibility_20
        ])
    
    
    