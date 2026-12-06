"""
rnn.py - the sequence model (Model C, book Section 6.4.1.2).

Input:  every 50-byte chunk of every program in the batch, stacked into one
        array of shape (total_chunks, 50), plus "spans" saying which rows
        belong to which program (see text_iterator.py).
Output: 2 logits per PROGRAM (benign, malware).

Layers (book's 5-layer description):
    1. Input:      the byte values (0-255, plus 256 for padding)
    2. Embedding:  each byte value -> a small learned vector (16 numbers)
    3. Bidirectional LSTM/GRU/RNN: reads each 50-byte chunk forward AND
       backward, learning patterns in byte order
    4. Summary:    add up the features of all chunks of a program
                   -> one vector per program (across_sum_layer)
    5. Output:     Dropout -> Dense(2)

Pick the recurrent layer type on the command line:
    python detection.py lstm    (the book reports LSTM results)
    python detection.py gru
    python detection.py rnn     (simple RNN; what the original __main__ trained)
"""
import config
import tensorflow as tf
from tensorflow.keras import layers
from tensorflow.keras.layers import LSTM, GRU, SimpleRNN, Bidirectional

class RNN_MAL(tf.keras.Model):
    def __init__(self, num_classes, rnn_type):
        """Initializes the RNN model
        :param num_classes: The number of classes in the dataset.
        :param rnn_type: basic rnn, rnn, gru
        """
        super(RNN_MAL, self).__init__(name="RNN_MAL")
        self.num_classes = num_classes
        
        def __graph__():
            self.embedding_layer = layers.Embedding(config.max_features, config.hidden_units)
            if rnn_type == 'lstm':
                self.rnn = LSTM(config.hidden_units, return_state=False, return_sequences=True)
            elif rnn_type == 'rnn':
                self.rnn = SimpleRNN(config.hidden_units, return_state=False, return_sequences=True)
            elif rnn_type == 'gru':
                self.rnn = GRU(config.hidden_units, return_state=False, return_sequences=True)
            self.biRNN = Bidirectional(self.rnn)
            self.dropout_layer1 = layers.Dropout(config.dropout)
            self.layernorm1 = layers.LayerNormalization(epsilon=1e-6)
            self.output_layer = layers.Dense(num_classes)
        __graph__()
    
    def call(self, inputs, training=False):
        # inputs = (all chunks of the batch, spans saying which rows belong to
        # which program). CHANGED: the original saved the spans as self.shape,
        # which current Keras does not allow inside call(), so they are now
        # passed along as a normal variable.
        x_input = inputs[0]
        spans = inputs[1]
        # (chunks, 50) byte values -> (chunks, 50, 16) learned vectors
        inputs_embedded = self.embedding_layer(x_input)
        # Forward + backward pass over each chunk -> (chunks, 50, 32)
        outputs = self.biRNN(inputs_embedded)
        outputs = self.layernorm1(outputs)
        # Flatten each chunk's output into one vector -> (chunks, 1600)
        outputs = tf.reshape(outputs, [-1, config.sequence_length * config.hidden_units * 2])
        # Add up the chunks of each program -> (programs, 1600)
        outputs = self.across_sum_layer(outputs, spans)
        outputs = self.dropout_layer1(outputs, training = training)
        logits = self.output_layer(outputs)
        return logits

    def across_sum_layer(self, attention_r, spans):
        """Summary layer: for each program, add up the rows of its chunks."""
        def sub_windows_sum(index_span):
            indices = tf.range(index_span[0], index_span[1])
            bag_hidden_mat = tf.gather(attention_r, indices)
            return tf.reduce_sum(bag_hidden_mat, 0)
        # map_fn runs sub_windows_sum once per program (once per row of spans).
        # CHANGED: dtype= was renamed to fn_output_signature= in TensorFlow.
        sort_pooling = tf.map_fn(sub_windows_sum, spans, fn_output_signature=tf.float32)
        return sort_pooling
