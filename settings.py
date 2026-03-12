NUM_CLIENTS = 50
UPDATE_TIMES = 200

MODEL = 'resnet_cifar'  # 'vgg_cifar', 'resnet_cifar' 'vgg_mnist'
DATASET = 'cifar10_noniid'  # 'cifar10_noniid', 'cifar10', 'mnist', 'mnist_noniid'
BATCH_SIZE = 64
LEARNINGRATE = 0.01

ASYNCHRONOUS = False

ALPHA_NONIID = 10

SHAPLEY_VALUE = False
EPSILON = 0.1  # using in SV

CLIENTS_TEST = False
POW = False
FEDPROX = True

OPEN_ENVIRONMENT = True

DATA_POISONING = True
