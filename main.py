import argparse
import os

from project_utils import train_model, generate_shap, generate_lime


def main():
    parser = argparse.ArgumentParser(description="Heart Disease DNN - Train and Explain")
    sub = parser.add_subparsers(dest="command", required=True)

    # train
    p_train = sub.add_parser("train", help="Train and save model")
    p_train.add_argument("--csv", default=os.path.join("data", "heart.csv"), help="Path to CSV dataset")
    p_train.add_argument("--models", default="models", help="Directory to save models")
    p_train.add_argument("--outputs", default="outputs", help="Directory to save outputs")
    p_train.add_argument("--epochs", type=int, default=100, help="Training epochs")
    p_train.add_argument("--batch_size", type=int, default=32, help="Batch size")

    # shap
    p_shap = sub.add_parser("shap", help="Generate SHAP explanations")
    p_shap.add_argument("--csv", default=os.path.join("data", "heart.csv"))
    p_shap.add_argument("--models", default="models")
    p_shap.add_argument("--outputs", default="outputs")
    p_shap.add_argument("--sample_size", type=int, default=200)

    # lime
    p_lime = sub.add_parser("lime", help="Generate LIME explanations")
    p_lime.add_argument("--csv", default=os.path.join("data", "heart.csv"))
    p_lime.add_argument("--models", default="models")
    p_lime.add_argument("--outputs", default="outputs")

    # streamlit
    sub.add_parser("run_streamlit", help="Launch demo app")

    args = parser.parse_args()

    if args.command == "train":
        paths = train_model(
            csv_path=args.csv,
            model_dir=args.models,
            outputs_dir=args.outputs,
            epochs=args.epochs,
            batch_size=args.batch_size,
        )
        print("Saved:", paths)

    elif args.command == "shap":
        paths = generate_shap(
            sample_size=args.sample_size,
            model_dir=args.models,
            csv_path=args.csv,
            outputs_dir=args.outputs,
        )
        print("Saved:", paths)

    elif args.command == "lime":
        path = generate_lime(
            model_dir=args.models,
            csv_path=args.csv,
            outputs_dir=args.outputs,
        )
        print("Saved:", path)

    elif args.command == "run_streamlit":
        # Defer to streamlit
        os.system("streamlit run app/streamlit_app.py")


if __name__ == "__main__":
    main()


