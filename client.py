import copy
import random
import settings
import model
import torch
import hashlib
from torchvision import datasets, transforms
from torch.utils import data


class Client:

    def __init__(self, server, client_id, printer):

        self.server = server
        self.client_id = client_id
        self.model = None
        self.loss_func = None
        self.optimizer = None
        self.train_loader = None
        self.printer = printer

        # Initialize local model according to configuration
        if settings.MODEL == 'vgg_cifar':
            self.model = model.VggCifar()
        elif settings.MODEL == 'vgg_mnist':
            self.model = model.VggMnist()

        self.model.to(torch.device('cuda:0'))

        self.loss_func = torch.nn.CrossEntropyLoss()

        self.optimizer = torch.optim.SGD(
            self.model.parameters(),
            lr=settings.LR
        )

    def generate_transaction_hash(self, weights):
        """
        Generate a hash representing the model update.
        This acts as a lightweight integrity proof for the transaction.
        """
        weight_string = str(weights)
        return hashlib.sha256(weight_string.encode()).hexdigest()

    def local_train(self):

        self.model.train()

        for epoch in range(settings.LOCAL_EPOCH):

            for data_batch, label in self.train_loader:

                data_batch = data_batch.to(torch.device('cuda:0'))
                label = label.to(torch.device('cuda:0'))

                pred = self.model(data_batch)

                loss = self.loss_func(pred, label)

                self.optimizer.zero_grad()

                loss.backward()

                self.optimizer.step()

        # After local training, prepare the model update
        weights = copy.deepcopy(self.model.state_dict())

        tx_hash = self.generate_transaction_hash(weights)

        transaction = {
            "client_id": self.client_id,
            "weights": weights,
            "hash": tx_hash,
            "signature": "client_{}".format(self.client_id)
        }

        # Submit update to the shared transaction pool
        self.server.transaction_pool.put(transaction)

        self.printer.print(
            "Client {} submitted transaction".format(self.client_id)
        )
