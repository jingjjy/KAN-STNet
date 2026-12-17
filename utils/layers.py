import numpy as np
import tensorflow as tf
import tensorflow.keras.layers as KL
import tensorflow.keras.backend as K


def batch_slice(inputs, graph_fn, batch_size, names=None):
    """Apply graph_fn to each sample in a batch, then stack results.

    Used because Matrix2Y / TimeConsistentLoss operate on a single sample
    (the delay embedding matrix is per-sample with shape [T, S]).
    """
    if not isinstance(inputs, list):
        inputs = [inputs]
    outputs = []
    for i in range(batch_size):
        inputs_slice = [x[i] for x in inputs]
        output_slice = graph_fn(*inputs_slice)
        if not isinstance(output_slice, (tuple, list)):
            output_slice = [output_slice]
        outputs.append(output_slice)
    outputs = list(zip(*outputs))
    if names is None:
        names = [None] * len(outputs)
    result = [tf.stack(o, axis=0, name=n) for o, n in zip(outputs, names)]
    return result[0] if len(result) == 1 else result


def get_same_idxs(sample_time_len, embedding_len):
    """Index groups identifying anti-diagonals of the delay embedding matrix.

    For an S x n embedding matrix D~, entries (i, j) and (i-1, j+1) map to the
    same physical time index t_{i+j-1}. Each returned group collects the
    coordinates {(i, j) | i+j = const} for one anti-diagonal.
    """
    same_idxs = []
    if embedding_len > sample_time_len:
        # not used by the three provided datasets (S < n in all of them),
        # kept for generality
        for start_col_idx in range(1, embedding_len):
            idxs = []
            row_num = min(start_col_idx + 1, sample_time_len)
            for row_idx in range(row_num):
                idx = np.zeros((1, 2), dtype=np.int32)
                idx[0, 0], idx[0, 1] = row_idx, start_col_idx - row_idx
                idxs.append(idx)
            same_idxs.append(np.concatenate(idxs))
        for start_col_idx in range(embedding_len - sample_time_len + 1, embedding_len - 1):
            idxs = []
            for i in range(embedding_len - start_col_idx):
                idx = np.zeros((1, 2), dtype=np.int32)
                idx[0, 0], idx[0, 1] = sample_time_len - 1 - i, start_col_idx + i
                idxs.append(idx)
            same_idxs.append(np.concatenate(idxs))
    else:
        for start_row_idx in range(1, sample_time_len):
            idxs = []
            col_num = min(start_row_idx + 1, embedding_len)
            for col_idx in range(col_num):
                idx = np.zeros((1, 2), dtype=np.int32)
                idx[0, 1], idx[0, 0] = col_idx, start_row_idx - col_idx
                idxs.append(idx)
            same_idxs.append(np.concatenate(idxs))
        for start_row_idx in range(sample_time_len - embedding_len + 1, sample_time_len - 1):
            idxs = []
            for i in range(sample_time_len - start_row_idx):
                idx = np.zeros((1, 2), dtype=np.int32)
                idx[0, 1], idx[0, 0] = embedding_len - 1 - i, start_row_idx + i
                idxs.append(idx)
            same_idxs.append(np.concatenate(idxs))
    return same_idxs


def get_known_mask(time_len, embedding_len):
    """Mask of known (historically observed) entries in D~.

    Upper-left region i+j-1 <= n is observed, i.e. mask=1 there, 0 elsewhere.
    """
    mask = np.ones([time_len, embedding_len], dtype=np.float32)
    for i in range(embedding_len - 1):
        mask[time_len - embedding_len + 1 + i, -(i + 1):] = 0.0
    return mask


class Matrix2Y(KL.Layer):
    """Algebraic inversion of the delay-embedding matrix to a forecast sequence.

    For each anti-diagonal of D~, average the entries sharing the same
    physical time index; return the S-1 future values.
    """

    def __init__(self, config, **kwargs):
        super(Matrix2Y, self).__init__(**kwargs)
        self.config = config
        # Keep only anti-diagonals that correspond to future time indices
        self.same_idxs = get_same_idxs(
            config.TRAIN_LEN, config.EMBEDDING_LEN
        )[config.TRAIN_LEN - 1:]

    def cal_mean_y(self, delay_matrix):
        predict_y = []
        for same_idx in self.same_idxs:
            same_y_s = tf.gather_nd(delay_matrix, same_idx)
            predict_y.append(tf.reduce_mean(same_y_s))
        predict_y.append(delay_matrix[-1, -1])
        return tf.stack(predict_y)

    def call(self, inputs, **kwargs):
        return batch_slice(inputs, self.cal_mean_y, self.config.BATCH_SIZE)


class PredictYLoss(KL.Layer):
    """RMSE between predicted sequence and ground truth (metric only)."""

    def call(self, inputs, **kwargs):
        y_true, y_pred = inputs
        return tf.sqrt(tf.reduce_mean(tf.square(y_true - y_pred)))


class KnownYLoss(KL.Layer):
    """L_known: masked MSE over the historically observed region of D~."""

    def __init__(self, config, **kwargs):
        super(KnownYLoss, self).__init__(**kwargs)
        self.config = config
        self.mask = tf.constant(
            get_known_mask(config.TRAIN_LEN, config.EMBEDDING_LEN)
        )

    def call(self, inputs, **kwargs):
        y_true, y_pred = inputs
        errors = tf.reduce_mean(tf.square(y_true - y_pred), axis=0)
        errors = tf.multiply(errors, self.mask)
        return tf.reduce_mean(errors)


class TimeConsistentLoss(KL.Layer):
    """L_tc: anti-diagonal variance penalty enforcing Hankel structure."""

    def __init__(self, config, **kwargs):
        super(TimeConsistentLoss, self).__init__(**kwargs)
        self.config = config
        self.same_idxs = get_same_idxs(
            config.TRAIN_LEN, config.EMBEDDING_LEN
        )

    def time_consistent_loss(self, delay_matrix):
        consistent_loss = []
        for same_idx in self.same_idxs:
            same_y_s = tf.gather_nd(delay_matrix, same_idx)
            mean_y = tf.reduce_mean(same_y_s)
            consistent_loss.append(
                tf.reduce_mean(tf.square(same_y_s - mean_y))
            )
        return tf.reduce_mean(tf.stack(consistent_loss))

    def call(self, inputs, **kwargs):
        return K.mean(
            batch_slice(inputs, self.time_consistent_loss, self.config.BATCH_SIZE)
        )