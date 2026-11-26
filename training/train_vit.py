"""Train the experimental 1D ViT on the same XRF simulations as the CNN."""

from training.train_cnn import main as train


def main(argv=None):
    train(argv, model_type="vit")


if __name__ == "__main__":
    main()
