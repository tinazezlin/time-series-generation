from kedro.pipeline import Pipeline, node, pipeline
from .nodes import random_generator_cols

def create_pipeline(**kwargs) -> Pipeline:
    generate_random_sequences = node(
        func=random_generator_cols, 
        inputs="sliced_data_20",
        outputs="random_generated_dict_20", 
        name="generate_random_sequences_node"
    )
    
    generate_random_sequences_60 = node(
        func=random_generator_cols, 
        inputs="sliced_data_60",
        outputs="random_generated_dict_60", 
        name="generate_random_sequences_node_60"
    )



    return Pipeline([generate_random_sequences,
                     generate_random_sequences_60
    ])