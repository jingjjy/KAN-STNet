"""Unified training entry point.Usage:
    python train.py --dataset lorenz96
    python train.py --dataset lorenz_time_invariant
    python train.py --dataset ks
"""
import argparse
import tensorflow as tf

from data import data_processing
from forecast import st_delay_model


def load_config(dataset):
    if dataset == 'lorenz96':
        from forecast.lorenz96 import lorenz96_config
        return lorenz96_config.Lorenz96Config()
    if dataset == 'lorenz_time_invariant':
        from forecast.lorenz_time_invariant import lorenz_time_invariant_config
        return lorenz_time_invariant_config.LorenzTimeInvariantConfig()
    if dataset == 'ks':
        from forecast.ks import ks_config
        return ks_config.KSConfig()
    raise ValueError(f'Unknown dataset: {dataset}')


def load_data(config, dataset):
    if dataset == 'lorenz96':
        return data_processing.load_lorenz96_data(
            N=config.K, F=config.F, time_range=(0, 3000), dt=0.02
        )
    if dataset == 'lorenz_time_invariant':
        # time-invariant Lorenz; n=3 → 9-dim state
        data = data_processing.load_lorenz_data(
            time_invariant=True, n=3, time=3000
        )
        return (data - data.mean(0)) / data.std(0)
    if dataset == 'ks':
        return data_processing.load_ks_data()
    raise ValueError(f'Unknown dataset: {dataset}')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=str, default='lorenz96',
                        choices=['lorenz96', 'lorenz_time_invariant', 'ks'])
    parser.add_argument('--epochs', type=int, default=None)
    parser.add_argument('--batch_size', type=int, default=None)
    parser.add_argument('--gpu', action='store_true')
    args = parser.parse_args()

    if args.gpu:
        gpus = tf.config.experimental.list_physical_devices('GPU')
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)

    config = load_config(args.dataset)
    if args.epochs is not None:
        config.EPOCHS = args.epochs
    if args.batch_size is not None:
        config.BATCH_SIZE = args.batch_size

    data = load_data(config, args.dataset)
    total_length = len(data)

    train_idxs, val_idxs, test_idxs = data_processing.get_data_idxs_as_predict_idx_no_overlap(
        total_length=total_length,
        train_len=config.TRAIN_LEN,
        embedding_len=config.EMBEDDING_LEN,
        rate=1,
        interval=60,
    )

    data, y = data_processing.add_noise(data, config)

    train_generator = st_delay_model.DataGeneratorForLengthCmp(
        data, y, train_idxs, config
    )
    val_generator = (None if val_idxs is None
                     else st_delay_model.DataGeneratorForLengthCmp(
                         data, y, val_idxs, config))

    model = st_delay_model.STDelayModel(
        config, mode='training', log_dir_suffix=config.name
    )
    model.compile()
    model.train(train_generator, val_generator)


if __name__ == '__main__':
    main()