import os

from datasets.data_prepare import build_data_and_save_for_splits


DATASET_CONFIGS = [
    {
        'input_csv': './datasets/admet.csv',
        'output_bin': './datasets/admet.bin',
        'output_csv': './datasets/admet_group.csv',
        'task_list_selected': None
    },
    {
        'input_csv': './datasets/tdc_admet_all.csv',
        'output_bin': './datasets/tdc_admet_all.bin',
        'output_csv': './datasets/tdc_admet_all_group.csv',
        'task_list_selected': None
    }
]


def build_graph_caches(dataset_configs):
    for config in dataset_configs:
        input_csv = config['input_csv']
        output_bin = config['output_bin']
        output_csv = config['output_csv']
        selected_tasks = config['task_list_selected']

        if not os.path.exists(input_csv):
            print(f"Skip: input file does not exist: {input_csv}")
            continue

        if os.path.exists(output_bin) and os.path.exists(output_csv):
            print(f"Skip: cached graph files already exist: {output_bin}, {output_csv}")
            continue

        print(f"Converting {input_csv} -> {output_bin}, {output_csv}")
        build_data_and_save_for_splits(
            origin_path=input_csv,
            save_path=output_bin,
            group_path=output_csv,
            task_list_selected=selected_tasks
        )
        print(f"Finished converting {input_csv}")


if __name__ == "__main__":
    build_graph_caches(DATASET_CONFIGS)
