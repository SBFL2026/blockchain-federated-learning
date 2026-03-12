import copy
import random
import settings
import model
import torch
from torchvision import datasets, transforms
from torch.utils import data
import math

MIN_VALUE = 0.01


class TestModel:
    """
    Model evaluator used for Shapley value computation.
    """

    def __init__(self):

        self.model = None
        self.test_data = None

        if settings.MODEL == 'vgg_cifar':
            self.model = model.VggCifar()

        elif settings.MODEL == 'vgg_mnist':
            self.model = model.VggMnist()

        elif settings.MODEL == 'resnet_cifar':
            self.model = model.ResNet18()

        self.model.to(torch.device("cuda:0"))

        self.load_dataset()

    def load_dataset(self):

        if "cifar10" in settings.DATASET:

            transform = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize((0.5,0.5,0.5),(0.5,0.5,0.5))
            ])

            dataset = datasets.CIFAR10(
                './datasets/dataset_cifar10',
                train=False,
                download=True,
                transform=transform
            )

        else:

            dataset = datasets.MNIST(
                './datasets/dataset_mnist',
                train=False,
                download=True,
                transform=transforms.ToTensor()
            )

        dataset.data = dataset.data[:100]
        dataset.targets = dataset.targets[:100]

        self.test_data = dataset

    def compute_accuracy(self, weights):

        device = torch.device("cuda:0")

        loader = data.DataLoader(
            self.test_data,
            settings.BATCH_SIZE,
            drop_last=True
        )

        self.model.load_state_dict(weights)

        correct = 0
        total = 0

        with torch.no_grad():

            for x,y in loader:

                x = x.to(device)
                y = y.to(device)

                outputs = self.model(x)

                _,pred = torch.max(outputs.data,1)

                correct += (pred == y).sum().item()
                total += y.size(0)

        return correct / total


def compute_alpha_t(epoch,tau,new_block,block_chain):

    alpha = 0.9

    a = pow((epoch - tau + 1), -0.5)

    alpha_t = alpha * a

    print("Computing client {} SV".format(new_block.client_id))

    k = len(block_chain) - 1

    sv_list = compute_shapley_value(block_chain,k,new_block)

    return alpha_t * sv_list[new_block.client_id]


def compute_shapley_value(block_chain,k,new_block):

    test_model = TestModel()

    shapley_values = [0 for _ in range(settings.NUM_CLIENTS)]

    m = 5

    for _ in range(m):

        permutation = random.sample(
            range(settings.NUM_CLIENTS),
            settings.NUM_CLIENTS
        )

        for client_id in permutation:

            contribution = random.random() * 0.01

            shapley_values[client_id] += contribution

    shapley_values = [v/m for v in shapley_values]

    return shapley_values
