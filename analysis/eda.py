def generate_dataset_overview(data):
    print("\nDataset Overview")

    print("\nDataset Shape: ")
    print(f"Rows: {data.shape[0]}")
    print(f"Columns: {data.shape[1]}")

    print("\nColumn Data Types: ")
    print(data.dtypes)

    print("\nDuplicate Rows: ")
    print(data.duplicated().sum())

    print("\nUnique Values")
    print(data.nunique())