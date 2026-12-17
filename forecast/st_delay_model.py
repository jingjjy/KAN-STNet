import datetime
import os

import numpy as np
import tensorflow as tf
import tensorflow.keras.backend as K
import tensorflow.keras.layers as KL
import tensorflow.keras.models as KM

from utils import layers


# ---------------------------------------------------------------------------
# Chebyshev-KAN temporal module
# ---------------------------------------------------------------------------
class ChebyKANLayer(tf.keras.layers.Layer):
    """Chebyshev-polynomial Kolmogorov-Arnold layer.

    For each (input channel q, output channel o) pair, learn a polynomial
    sum_{p=0}^{P} W[q, o, p] T_p(tanh(tanh(x))).
    """

    def __init__(self, in_features, out_features, degree, **kwargs):
        super().__init__(**kwargs)
        self.cheby_coeffs = self.add_weight(
            name=f"{kwargs.get('name', 'cheby_kan')}/cheby_coeffs",
            shape=(in_features, out_features, degree + 1),
            initializer='glorot_uniform',
            trainable=True,
        )
        self.epsilon = 1e-7
        self.arange = tf.range(0, degree + 1, dtype=tf.float32)

    def call(self, x):
        # x: [B, T, m]
        x_norm = tf.tanh(tf.tanh(x))
        x_clip = tf.clip_by_value(x_norm, -1 + self.epsilon, 1 - self.epsilon)
        theta = tf.acos(x_clip)                                    # [B, T, m]
        theta_exp = tf.expand_dims(theta, axis=-1)                 # [B, T, m, 1]
        basis = tf.cos(theta_exp * self.arange)                    # [B, T, m, P+1]
        return tf.einsum('btmp,mop->bto', basis, self.cheby_coeffs)


class M_KAN_Block(tf.keras.layers.Layer):
    """One KAN temporal block: Chebyshev-KAN + parallel SeparableConv1D."""

    def __init__(self, in_channels, out_channels, order, kernel_size=3, **kwargs):
        super().__init__(**kwargs)
        self.channel_mixer = ChebyKANLayer(
            in_channels, out_channels, min(order, 3),
            name=f"{self.name}/channel_mixer",
        )
        self.temporal_conv = tf.keras.layers.SeparableConv1D(
            filters=out_channels,
            kernel_size=kernel_size,
            padding='same',
            depth_multiplier=1,
            use_bias=False,
            name=f"{self.name}/temporal_conv",
        )

    def call(self, inputs):
        return self.channel_mixer(inputs) + self.temporal_conv(inputs)


# ---------------------------------------------------------------------------
# Spatial CNN-MLP module
# ---------------------------------------------------------------------------
def spatial_cnn_mlp(inputs, cnn_filters, mlp_units, kernel_sizes=None,
                    activation='relu', name_prefix='spatial',
                    kernel_initializer='glorot_uniform', weight_decay=0.0):
    """Time-distributed CNN-MLP operating along the variable axis."""
    if kernel_sizes is None:
        kernel_sizes = [5] * len(cnn_filters)

    x = KL.Lambda(lambda x: tf.expand_dims(x, axis=-1))(inputs)
    for i, (filters, k_size) in enumerate(zip(cnn_filters, kernel_sizes)):
        x = KL.TimeDistributed(
            KL.Conv1D(
                filters=filters,
                kernel_size=k_size,
                padding='same',
                activation=activation,
                kernel_initializer=kernel_initializer,
                name=f"{name_prefix}/Conv1D_{i}",
            )
        )(x)
    x = KL.TimeDistributed(KL.Flatten(), name=f"{name_prefix}_flatten")(x)

    n = len(mlp_units)
    for i in range(n - 1):
        x = KL.TimeDistributed(KL.Dense(
            mlp_units[i],
            activation=activation,
            kernel_initializer=kernel_initializer,
            kernel_regularizer=tf.keras.regularizers.l2(weight_decay),
            name=f"{name_prefix}_Dense{i + 1}",
        ))(x)
    x = KL.TimeDistributed(KL.Dense(
        mlp_units[-1],
        activation=None,
        name=f"{name_prefix}_Dense{n}",
    ))(x)
    return x


# ---------------------------------------------------------------------------
# Manifold projection (time-distributed MLP)
# ---------------------------------------------------------------------------
def time_distributed_graph(input_tensor, nodes, last_activation, activation,
                           name_prefix, kernel_initializer, weight_decay):
    x = input_tensor
    n = len(nodes)
    for i in range(n - 1):
        x = KL.TimeDistributed(KL.Dense(
            nodes[i],
            activation=activation,
            kernel_initializer=kernel_initializer,
            kernel_regularizer=tf.keras.regularizers.l2(weight_decay),
            name=f"{name_prefix}_Dense{i + 1}",
        ))(x)
    x = KL.TimeDistributed(KL.Dense(
        nodes[-1],
        activation=activation if last_activation else None,
        kernel_initializer=kernel_initializer,
        kernel_regularizer=tf.keras.regularizers.l2(weight_decay),
        name=f"{name_prefix}_Dense{n}",
    ))(x)
    return x


# ---------------------------------------------------------------------------
# Fusion module
# ---------------------------------------------------------------------------
def film_fusion(spatial_features, temporal_features, name_prefix='film_fusion'):
    """FiLM: D_fused = M_time + (gamma * M_spatial + beta)."""
    dim = spatial_features.shape[-1]
    gamma = KL.Dense(dim, name=f'{name_prefix}_gamma')(temporal_features)
    beta = KL.Dense(dim, name=f'{name_prefix}_beta')(temporal_features)
    modulated = gamma * spatial_features + beta
    return KL.Add()([modulated, temporal_features])


def gated_fusion(spatial_features, temporal_features, hidden_dim=None,
                 name_prefix='gated_fusion'):
    if hidden_dim is None:
        hidden_dim = spatial_features.shape[-1]
    gate = KL.Dense(hidden_dim, activation='sigmoid', name=f'{name_prefix}_gate')(
        KL.Concatenate()([spatial_features, temporal_features])
    )
    return gate * spatial_features + (1 - gate) * temporal_features


# ---------------------------------------------------------------------------
# Data generator
# ---------------------------------------------------------------------------
class DataGeneratorForLengthCmp(tf.keras.utils.Sequence):
    """Yields (input_x, gt_delay_matrix, gt_y) triples.

    For a sample anchored at t_idx:
      input_x  = data[t_idx - TRAIN_LEN : t_idx]               shape [n, m]
      gt_matrix= overlapping windows of the target variable    shape [n, S]
      gt_y     = future target sequence                        shape [S-1,]
    """

    def __init__(self, data_x, y, idxs, config, shuffle=True):
        self.data_x = data_x
        self.y = y
        self.idxs = idxs
        self.config = config
        self.shuffle = shuffle

    def __len__(self):
        return len(self.idxs) // self.config.BATCH_SIZE

    def __getitem__(self, item):
        batch = self.get_batch(item)
        return [batch[0][0], batch[1][0], batch[2]], []

    def get_item(self):
        for i in range(len(self.idxs) // self.config.BATCH_SIZE):
            yield self.get_batch(i)

    def get_sample(self, t_idx):
        y_matrix = []
        for i in range(self.config.TRAIN_LEN):
            y_matrix.append(self.data_x[
                t_idx - self.config.TRAIN_LEN + i:
                t_idx - self.config.TRAIN_LEN + i + self.config.EMBEDDING_LEN,
                self.config.Y_IDX
            ])
        y_matrix = np.stack(y_matrix)
        x = self.data_x[t_idx - self.config.TRAIN_LEN: t_idx]
        return x, y_matrix, self.y[
            t_idx: t_idx + self.config.EMBEDDING_LEN - 1
        ]

    def get_batch(self, b_idx):
        xs, y_matrixs, ys = [], [], []
        for i in range(self.config.BATCH_SIZE):
            t_idx = self.idxs[b_idx * self.config.BATCH_SIZE + i]
            x, y_matrix, y = self.get_sample(t_idx)
            xs.append(x)
            y_matrixs.append(y_matrix)
            ys.append(y)
        return [np.stack(xs)], [np.stack(y_matrixs)], np.stack(ys)

    def on_epoch_end(self):
        if self.shuffle:
            np.random.shuffle(self.idxs)


# ---------------------------------------------------------------------------
# Full model
# ---------------------------------------------------------------------------
class STDelayModel(object):
    def __init__(self, config, mode='training', log_dir_suffix=None):
        self.config = config
        self.mode = mode
        self.model = self.build_model()
        self.model.summary()
        self.epoch = 0
        self.log_dir_suffix = log_dir_suffix
        self.log_dir = self.get_log_dir()

    # ----- temporal module -----
    def _build_mkan_encoder(self):
        """Stack of Chebyshev-KAN blocks (see §3.1 of the method)."""
        enc_layers = []
        in_channels = self.config.K
        for i, out_channels in enumerate(self.config.ENCODER_NODES):
            order = self.config.BASE_ORDER + i
            enc_layers.append(M_KAN_Block(
                in_channels=in_channels,
                out_channels=out_channels,
                order=order,
                kernel_size=3,
                name=f'temporal_conv_block_{i}',
            ))
            in_channels = out_channels
        return tf.keras.Sequential(enc_layers, name='tcn_encoder')

    # ----- full model -----
    def build_model(self):
        input = KL.Input(
            shape=(self.config.TRAIN_LEN, self.config.K),
            name='input', dtype=tf.float32,
        )
        if self.mode == 'training':
            gt_y_matrix = KL.Input(
                shape=(self.config.TRAIN_LEN, self.config.EMBEDDING_LEN),
                name='gt_y_matrix', dtype=tf.float32,
            )
            gt_y = KL.Input(
                shape=(self.config.EMBEDDING_LEN - 1,),
                name='gt_y', dtype=tf.float32,
            )

        input_drop = KL.SpatialDropout1D(
            rate=self.config.DROP_RATE, name='input_drop'
        )(input)

        if not self.config.MERGE_ONLY:
            # Spatial module
            kernel_sizes = getattr(self.config, 'SPATIAL_KERNEL_SIZES', None)
            spatial_features = spatial_cnn_mlp(
                inputs=input_drop,
                cnn_filters=self.config.CNN_FILTERS,
                kernel_sizes=kernel_sizes,
                mlp_units=self.config.SPATIAL_NODES,
                activation=self.config.ACITVATION,
                name_prefix='spatial',
                kernel_initializer=self.config.KERNEL_INITIALIZER,
                weight_decay=self.config.WEIGHT_DECAY,
            )

            # Temporal module
            temporal_features = self._build_mkan_encoder()(input_drop)

            # Fusion module
            merge_func = self.config.MERGE_FUNC
            if merge_func == 'add':
                merge_features = KL.Add(name='merge_features')(
                    [spatial_features, temporal_features]
                )
            elif merge_func == 'concat':
                merge_features = KL.Concatenate(name='merge_features')(
                    [spatial_features, temporal_features]
                )
            elif merge_func == 'gated':
                merge_features = gated_fusion(
                    spatial_features, temporal_features,
                    name_prefix='merge_gated',
                )
            elif merge_func == 'film':
                merge_features = film_fusion(
                    spatial_features, temporal_features,
                    name_prefix='merge_film',
                )
            else:
                raise ValueError(f'Unknown MERGE_FUNC: {merge_func}')
        else:
            merge_features = input_drop

        # Manifold projection block
        delay_output = time_distributed_graph(
            merge_features,
            self.config.MERGE_MAP_NODES,
            last_activation=False,
            activation=self.config.ACITVATION,
            name_prefix='merge_delay',
            kernel_initializer=self.config.KERNEL_INITIALIZER,
            weight_decay=self.config.WEIGHT_DECAY,
        )

        # Algebraic inversion
        predict_y = layers.Matrix2Y(self.config, name='predict_y')(delay_output)

        if self.mode == 'training':
            known_y_loss = layers.KnownYLoss(
                self.config, name='known_y_loss'
            )([gt_y_matrix, delay_output])
            consistent_loss = layers.TimeConsistentLoss(
                self.config, name='consistent_loss'
            )(delay_output)
            predict_y_loss = layers.PredictYLoss(
                name='predict_y_loss'
            )([gt_y, predict_y])

            return KM.Model(
                inputs=[input, gt_y_matrix, gt_y],
                outputs=[delay_output, predict_y,
                         known_y_loss, consistent_loss, predict_y_loss],
            )
        return KM.Model(inputs=input, outputs=[delay_output, predict_y])

    def compile(self):
        optimizer = tf.keras.optimizers.Adam(lr=self.config.LR)

        # Training losses: L_total = λ_tc * L_tc + λ_known * L_known
        loss_names = ['known_y_loss', 'consistent_loss']
        for loss_name in loss_names:
            layer = self.model.get_layer(loss_name)
            loss = layer.output * self.config.LOSS_WEIGHTS.get(loss_name, 1.0)
            self.model.add_loss(loss)

        self.model.compile(optimizer=optimizer,
                           loss=[None] * len(self.model.outputs))

        # Metrics: L_known, L_tc, L_predict (the last is metric-only)
        metric_names = loss_names + ['predict_y_loss']
        for name in metric_names:
            layer = self.model.get_layer(name)
            value = layer.output * self.config.LOSS_WEIGHTS.get(name, 1.0)
            self.model.add_metric(value, name=name, aggregation='mean')

    def load_weights(self, checkpoint_prefix):
        if checkpoint_prefix.endswith('.index'):
            checkpoint_prefix = checkpoint_prefix.replace('.index', '')
        self.model.load_weights(checkpoint_prefix)

    def get_log_dir(self):
        time_stamp = datetime.datetime.now()
        suffix = f'({self.log_dir_suffix})' if self.log_dir_suffix else ''
        return os.path.join(
            'logs', time_stamp.strftime('%Y_%m_%d-%H_%M_%S') + suffix
        )

    def train(self, train_generator, val_generator):
        os.makedirs(self.log_dir, exist_ok=True)
        if val_generator is not None:
            filepath_format = os.path.join(
                self.log_dir,
                'weights_epoch_{epoch:04d}_loss_{loss:.3f}'
                '_val_loss_{val_loss:.3f}_predict_loss_{predict_y_loss:.3f}.h5',
            )
        else:
            filepath_format = os.path.join(
                self.log_dir,
                'weights_epoch_{epoch:04d}_loss_{loss:.3f}'
                '_predict_loss_{predict_y_loss:.3f}.h5',
            )

        callbacks = [tf.keras.callbacks.ModelCheckpoint(
            filepath_format,
            save_weights_only=True,
            save_format='h5',
            save_best_only=False,
            mode='auto',
        )]

        fit_args = dict(
            x=train_generator,
            initial_epoch=self.epoch,
            epochs=self.config.EPOCHS,
            callbacks=callbacks,
            max_queue_size=10,
            workers=1,
            use_multiprocessing=False,
            shuffle=True,
        )
        if val_generator is not None:
            fit_args['validation_data'] = val_generator
            fit_args['validation_steps'] = self.config.VALIDATION_STEPS
        self.model.fit(**fit_args)