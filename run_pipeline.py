from app.pipeline import run_training_pipeline


if __name__ == "__main__":
    dataset, metrics = run_training_pipeline()
    print("Pipeline finished.")
    print(f"Rows processed: {len(dataset)}")
    print("Model metrics:")
    for key, value in metrics.items():
        print(f" - {key}: {value}")
