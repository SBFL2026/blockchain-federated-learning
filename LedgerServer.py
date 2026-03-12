import queue
import settings
import model
import torch
import copy
import time
from block_chain.new_block import Block
from block_chain.shapley_value import compute_alpha_t


class LedgerServer:

    def __init__(self, update_times, printer):

        self.update_times = update_times

        # Shared transaction pool collecting client updates
        self.transaction_pool = queue.Queue()

        self.running = True
        self.clients = None
        self.model = None
        self.printer = printer

        # Blockchain-style ledger storing blocks of updates
        self.chain = []

        if settings.MODEL == 'vgg_cifar':
            self.model = model.VggCifar()
        elif settings.MODEL == 'vgg_mnist':
            self.model = model.VggMnist()

        self.model.to(torch.device('cuda:0'))

    def set_clients(self, clients):
        self.clients = clients

    def verify_transactions(self, transactions):
        """
        Simple verification procedure.
        Ensures each transaction contains the required fields.
        """

        verified = []

        for tx in transactions:

            if (
                "weights" in tx
                and "hash" in tx
                and "signature" in tx
            ):
                verified.append(tx)

        return verified

    def aggregate(self, weights_list):

        avg_weights = copy.deepcopy(weights_list[0])

        for key in avg_weights.keys():

            for i in range(1, len(weights_list)):
                avg_weights[key] += weights_list[i][key]

            avg_weights[key] = avg_weights[key] / len(weights_list)

        return avg_weights

    def update_model(self, transactions):

        weights_list = []

        for tx in transactions:
            weights_list.append(tx["weights"])

        new_weights = self.aggregate(weights_list)

        self.model.load_state_dict(new_weights)

    def generate_block(self, transactions):
        """
        Package verified transactions into a block and append it to the ledger.
        """

        block = Block()

        block.index = len(self.chain)

        block.transactions = transactions

        block.previous_hash = self.chain[-1].hash if len(self.chain) > 0 else "0"

        block.timestamp = time.time()

        block.hash = block.calculate_hash()

        self.chain.append(block)

        return block

    def run(self):

        for round_idx in range(self.update_times):

            transactions = []

            # Collect client updates
            while len(transactions) < settings.NUM_CLIENTS:

                tx = self.transaction_pool.get()

                transactions.append(tx)

            self.printer.print(
                "Collected transactions: {}".format(len(transactions))
            )

            # Transaction validation step
            transactions = self.verify_transactions(transactions)

            # Contribution evaluation
            alpha_t = compute_alpha_t(transactions)

            for i in range(len(transactions)):
                transactions[i]["alpha"] = alpha_t[i]

            # Federated aggregation
            self.update_model(transactions)

            # Record the round into the ledger
            block = self.generate_block(transactions)

            self.printer.print(
                "Block {} generated".format(block.index)
            )
