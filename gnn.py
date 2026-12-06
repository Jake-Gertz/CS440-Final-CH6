"""
gnn.py - the graph neural network, DGCNN (Model D, book Section 6.4.1.3).

Input:  a batch of control flow graphs (see binary2cfg.py and graph_iterator.py).
        All graphs in a batch are combined into one big graph with no edges
        between different programs, plus "graph_indexes" saying which node
        rows belong to which program.
Output: 2 logits per program (benign, malware).

Architecture (unchanged from the original):
    1. Three graph convolution layers (32 features each). Each layer lets every
       node mix its own features with its neighbors' features (book Eq. 6.2):
           H_next = tanh( D^-1 (A + I) H W )
       A = adjacency matrix (who is connected to whom), I = each node to itself,
       D^-1 = divide by the number of neighbors (an average), W = learned weights.
    2. SortPooling: sort each graph's nodes by their last feature and keep the
       top k = 1000 nodes (pad with zeros if the graph is smaller). This gives
       every graph the same size no matter how many nodes it had.
    3. 1D convolutions + Dense(16) + Dropout + Dense(2) to classify.

CHANGED from the original (marked in the code below):
    * The graph convolution weights were plain tf.Variables kept in a Python
      list. Current Keras does not track those as model weights, so the
      optimizer would never update them (the 3 graph layers would stay random).
      They are now created with add_weight(), which Keras tracks.
    * layers.experimental.preprocessing.Rescaling no longer exists; replaced
      with layers.Rescaling (same math: divide byte values by 257).
    * The model now takes its inputs as one tuple and passes the sparse
      matrices along as normal variables instead of saving them as attributes
      during call(), which current Keras does not allow.
    * tf.map_fn's dtype= argument was renamed fn_output_signature=.
    * The starting values of the graph convolution weights can now use the
      standard Glorot method instead of the original spread of 1.0, which
      pushed every tanh output to +1 or -1 (see gnn_weight_init in config.py).
"""
import config
import tensorflow as tf
from tensorflow.keras import layers


class GNN_MAL(tf.keras.Model):
    def __init__(self, num_classes):
        """Initializes the GNN model
        :param num_classes: The number of classes in the dataset.
        """
        super(GNN_MAL, self).__init__(name="GNN_MAL")
        self.num_classes = num_classes
        self.gcnn_dims = config.gcnn_dims
        self.k = config.top_k

        # CHANGED: renamed from self.loss (that name is reserved by Keras).
        self.loss_fn = tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True)
        # clipnorm limits how big one update can be, which keeps training stable.
        self.opt = tf.optimizers.Adam(learning_rate=config.gnn_learning_rate, clipnorm=config.max_gradient_norm)

        # Node features are byte values 0-257, so dividing by 257 scales them to 0..1.
        self.normalization_layer = layers.Rescaling(1. / 257)
        # One weight matrix W per graph convolution layer: 345 -> 32 -> 32 -> 32.
        # CHANGED: the starting values of W now depend on config.gnn_weight_init
        # (see config.py). 'original' reproduces the original code's
        # tf.random.truncated_normal (spread 1.0), which saturates tanh.
        if config.gnn_weight_init == 'original':
            initializer = tf.keras.initializers.TruncatedNormal(stddev=1.0)
        else:
            initializer = tf.keras.initializers.GlorotUniform()
        self.weight_matrix = []
        in_dim = config.feature_dim
        for i, dim in enumerate(self.gcnn_dims):
            self.weight_matrix.append(self.add_weight(
                shape=(in_dim, dim), name='gcn_weight_%d' % i,
                initializer=initializer))
            in_dim = dim
        self.first_conv_layer = layers.Conv1D(16, sum(self.gcnn_dims), strides=sum(self.gcnn_dims), padding='same', activation='relu')
        self.first_pooling_layer = layers.MaxPooling1D()
        self.second_conv_layer = layers.Conv1D(32, 4, padding='same', activation='relu')
        self.flatten_layer = tf.keras.layers.Flatten()
        self.dense_layer = layers.Dense(16, activation=tf.nn.relu)
        # Dropout, to avoid overfitting
        self.dropout_layer = tf.keras.layers.Dropout(config.dropout)
        # Readout layer
        self.output_layer = layers.Dense(num_classes)

    def call(self, inputs, training=False):
        indices, values, shape, features, index_degree_0, index_degree_1, graph_indexes = inputs
        # A: which nodes are connected (stored as a sparse matrix, since most pairs are not).
        adjacent = tf.sparse.SparseTensor(tf.cast(indices, tf.int64), values, tf.cast(shape, tf.int64))
        adjacent = tf.sparse.reorder(adjacent)
        # D^-1: one over each node's number of neighbors, on the diagonal.
        degree_inv = tf.sparse.SparseTensor(tf.cast(index_degree_0, tf.int64), index_degree_1, tf.cast(shape, tf.int64))
        features = self.normalization_layer(tf.cast(features, tf.float32))

        gcnns_outputs = self.gcnn_layers(features, adjacent, degree_inv)
        emmbed = self.sort_pooling_layer(gcnns_outputs, tf.convert_to_tensor(graph_indexes))
        cnn_1d = self.cnn1d_layers(emmbed)
        output = self.fc_layer(cnn_1d)
        dropout_layer = self.dropout_layer(output, training=training)
        logits = self.output_layer(dropout_layer)
        return logits

    def gcnn_layer(self, input_Z, W, adjacent, degree_inv):
        AZ = tf.sparse.sparse_dense_matmul(adjacent, input_Z)      # AZ
        AZ = tf.add(AZ, input_Z)                                   # AZ+Z = (A+I)Z
        AZW = tf.matmul(AZ, W)                                     # (A+I)ZW
        DAZW = tf.sparse.sparse_dense_matmul(degree_inv, AZW)      # D^-1AZW
        return tf.nn.tanh(DAZW)                                    # tanh activation

    def gcnn_layers(self, Z, adjacent, degree_inv):
        # Run the 3 graph convolution layers and keep every layer's output
        # side by side (32 + 32 + 32 = 96 features per node).
        Z1_h = []
        for i in range(len(self.gcnn_dims)):
            Z = self.gcnn_layer(Z, self.weight_matrix[i], adjacent, degree_inv)
            Z1_h.append(Z)
        Z1_h = tf.concat(Z1_h, 1)
        return Z1_h

    def sort_pooling_layer(self, gcnn_out, graph_indexes):
        def sort_a_graph(index_span):
            indices = tf.range(index_span[0], index_span[1])  # this graph's node rows
            graph_feature = tf.gather(gcnn_out, indices)      # this graph's node features

            graph_size = index_span[1] - index_span[0]
            k = tf.cond(self.k > graph_size, lambda: graph_size, lambda: self.k)  # keep at most k nodes
            # Sort the nodes by their last feature and keep the top k as the graph's representation.
            top_k = tf.gather(graph_feature, tf.nn.top_k(graph_feature[:, -1], k=k).indices)

            # If the graph has fewer than k nodes, add rows of zeros.
            zeros = tf.zeros([self.k - k, sum(self.gcnn_dims)], dtype=tf.float32)
            top_k = tf.concat([top_k, zeros], 0)
            return top_k

        # map_fn runs sort_a_graph once per graph in the batch.
        sort_pooling = tf.map_fn(sort_a_graph, graph_indexes, fn_output_signature=tf.float32)
        return sort_pooling

    def cnn1d_layers(self, inputs):
        total_dim = sum(self.gcnn_dims)
        graph_embeddings = tf.reshape(inputs, [-1, self.k * total_dim, 1])  # (batch, width, channel)
        first_conv = self.first_conv_layer(graph_embeddings)
        first_conv_pool = self.first_pooling_layer(first_conv)

        second_conv = self.second_conv_layer(first_conv_pool)
        return second_conv

    def fc_layer(self, inputs):
        cnn1d_embed = self.flatten_layer(inputs)
        outputs = self.dense_layer(cnn1d_embed)
        return outputs
