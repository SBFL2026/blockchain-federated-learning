import hashlib
import time


class Block:

    def __init__(self):

        # Position of the block in the chain
        self.index = None

        # Transactions included in this block
        self.transactions = None

        # Block creation timestamp
        self.timestamp = None

        # Hash pointer linking to the previous block
        self.previous_hash = None

        # Hash of the current block
        self.hash = None

    def calculate_hash(self):
        """
        Compute the cryptographic hash of the block content.
        """

        block_string = (
            str(self.index)
            + str(self.transactions)
            + str(self.timestamp)
            + str(self.previous_hash)
        )

        return hashlib.sha256(block_string.encode()).hexdigest()
