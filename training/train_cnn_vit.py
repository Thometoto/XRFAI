"""Train the hybrid CNN–ViT."""

from training.train_cnn import main as train


if __name__ == "__main__":
    train(model_type="cnn_vit")
