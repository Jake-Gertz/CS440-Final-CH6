benign_label = 0
malware_label = 1

num_classes = 2
max_gradient_norm = 1.0
dropout = 0.5
batch_size = 500
epochs = 50

# cnn mlp
img_height = 32
img_width = 32
image_type = 'L'
channel = 1

# gcnn 
gcnn_dims = [32, 32, 32]
feature_dim = 345
top_k = 1000

# rnn
hidden_units = 16
sequence_length = 50#500
# Number of different input values: bytes 0-255 plus the padding value.
# The sequence model pads with 256 (= max_features - 1). The graph model's
# node features are padded with 257 (= max_features), as in the original code.
max_features = 257#TODO
max_size = 1000000

data_dir = 'data/'+image_type+'/'
model_save_path = "models/"
seed = 2612

# ---------------------------------------------------------------------------
# NEW SETTINGS (added for our CS440 replication). Everything above this line
# is unchanged from the original repo.
# ---------------------------------------------------------------------------

# Train / validation / test split for the image models. These match the
# percentages stated in the book (Section 6.4.2). The original code instead
# did an 80/20 train/test split and used the test set for validation.
train_fraction = 0.70
val_fraction = 0.10
test_fraction = 0.20
# File that stores which image goes in which split (written by tf_utils.py cnn).
image_split_data = "data/image_split.pickle"
# Folder where metrics, charts, and the confusion matrices are saved.
# Each run gets its own subfolder: results/<run name>/ (see --name in detection.py).
results_path = "results/"

# Model A: the repo's small CNN (cnn.py)
# The original code used Adam's built-in default learning rate (0.001) without
# a setting for it. This makes it adjustable. 0.001 gives the original behavior.
cnn_learning_rate = 1e-3

# Model C: the BiLSTM / BiGRU / BiRNN sequence model (rnn.py)
# The original batch of 500 whole programs needs more than 12 GB of GPU memory,
# because each program becomes thousands of byte chunks. Now a batch holds at
# most rnn_batch_size programs AND at most rnn_max_chunks 50-byte chunks in
# total. 60,000 chunks ran the 8 GB GPU out of memory, so we use 30,000.
# (It must also stay below 65,535, the most sequences NVIDIA's cuDNN LSTM can
# process in one call.)
rnn_batch_size = 8
rnn_max_chunks = 30000
rnn_epochs = 20
rnn_learning_rate = 1e-3
# Only the first max_size bytes (set above, 1,000,000 = about 1 MB) of each
# program are used by the sequence model. This setting already existed in the
# original config but was unused. It affects about 4% of benign files and no
# malware files in our dataset.

# Model D: the DGCNN graph model (gnn.py)
# The original used batch_size (500) graphs per batch and a learning rate of 0.03.
# Our corrected graphs have up to ~26,000 nodes each, so 500 at once would not
# fit in memory.
# CHANGED: the original learning rate 0.03 did not work on our real graphs.
# The model got stuck answering "malware" for every program (50% accuracy,
# see results/gnn/). With 0.001 (the usual default for Adam) it learns.
gnn_batch_size = 16
gnn_epochs = 30
gnn_learning_rate = 0.001
# CHANGED: how the graph convolution weights W start out before training.
#   'original': random numbers with a spread (standard deviation) of 1.0, as in
#       the original code. With 345 input features per node, W times the
#       features gives very large numbers, so tanh outputs almost exactly +1 or
#       -1 for every node ("saturation"). Then nearly all nodes look alike, and
#       the gradients that should teach W are close to zero.
#   'glorot': the standard Keras default (Glorot / Xavier uniform). It scales
#       the spread to the layer size (about 0.08 for 345 -> 32), so tanh stays
#       in its useful middle range.
# Runs gnn and gnn_lr0001 used 'original'; run gnn_glorot uses 'glorot'.
gnn_weight_init = 'glorot'

# Model B: ResNet-50 transfer learning (resnet.py)
# ImageNet ResNet-50 was trained on 224x224 photos, so we resize the malware
# images to that size for this model. (Model A keeps the original 32x32.)
resnet_img_size = 224
# A smaller batch than Model A, so 224x224 images fit in the 8 GB GPU.
resnet_batch_size = 32
# Phase 1: train only the new top layer, ResNet-50 frozen.
resnet_epochs = 15
resnet_learning_rate = 1e-3
# Phase 2 (fine-tuning, suggested by the book): unfreeze the last few
# ResNet-50 layers and keep training with a much lower learning rate.
resnet_finetune_epochs = 10
resnet_finetune_learning_rate = 1e-5
resnet_finetune_layers = 30
