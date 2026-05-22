from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from src import config


def get_mnist_loaders() -> tuple[DataLoader, DataLoader]:
    transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize((config.MNIST_MEAN,), (config.MNIST_STD,)),
        ]
    )
    train_set = datasets.MNIST(
        root=str(config.DATA_DIR),
        train=True,
        download=True,
        transform=transform,
    )
    test_set = datasets.MNIST(
        root=str(config.DATA_DIR),
        train=False,
        download=True,
        transform=transform,
    )
    train_loader = DataLoader(
        train_set,
        batch_size=config.BATCH_SIZE,
        shuffle=True,
        num_workers=config.NUM_WORKERS,
    )
    test_loader = DataLoader(
        test_set,
        batch_size=config.BATCH_SIZE,
        shuffle=False,
        num_workers=config.NUM_WORKERS,
    )
    return train_loader, test_loader
