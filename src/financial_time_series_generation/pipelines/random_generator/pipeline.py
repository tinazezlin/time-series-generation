from kedro.pipeline import Pipeline, node, pipeline
from .nodes import random_generator_cols

def create_pipeline(**kwargs) -> Pipeline:
    generate_random_sequences = node(
        func=random_generator_cols, 
        inputs="sliced_data_20",
        outputs="random_generated_dict_20", 
        name="generate_random_sequences_node"
    )


    return Pipeline([generate_random_sequences
    ])