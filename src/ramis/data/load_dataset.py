def load_dataset(dataset_name, batch_size, dataset_path=None):
    dataset_name = dataset_name.lower()  # cast dataset_name to lower case
    if "h2c" in dataset_name:
        from .datasets.heterogeneous_2d_clusters import create_heterogeneous_2d_dataloader
        train_loader, test_loader = create_heterogeneous_2d_dataloader(batch_size=batch_size, dataset_path=dataset_path)
    else:
        raise Exception("Dataset name not found.")

    return train_loader, test_loader
