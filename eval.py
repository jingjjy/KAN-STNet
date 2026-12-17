"""
Usage:
    python eval.py --dataset lorenz96 --weights path/to/weights.h5
    python eval.py --dataset ks --weights path/to/weights.h5
    python eval.py --dataset lorenz_time_invariant --weights path/to/weights.h5
"""
import argparse
import json
import os
import pickle

import matplotlib
matplotlib.use('agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from scipy.stats import pearsonr

from data import data_processing
from forecast import st_delay_model
from utils import utils


# ---------------------------------------------------------------------------
# Data + config selection
# ---------------------------------------------------------------------------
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
        data = data_processing.load_lorenz_data(
            time_invariant=True, n=30, time=3000
        )
        return (data - data.mean(0)) / data.std(0)
    if dataset == 'ks':
        return data_processing.load_ks_data()
    raise ValueError(f'Unknown dataset: {dataset}')


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------
def draw_pic(known_y, label_y, predict_y, loss, pcc, path,
             x_label='Time', y_label='$d_{k}$', title=''):
    plt.rcParams['figure.figsize'] = (8, 6)
    plt.rcParams['savefig.dpi'] = 200
    fs = 17
    plt.title(f"{title}\nRMSE:{loss:.4f}, PCC:{pcc:.5f}",
              fontdict={'family': 'Times New Roman', 'size': fs})
    plt.xlabel(x_label, fontdict={'family': 'Times New Roman', 'size': fs})
    plt.ylabel(y_label, fontdict={'family': 'Times New Roman', 'size': fs})
    plt.yticks(fontproperties='Times New Roman', size=fs)
    plt.xticks(fontproperties='Times New Roman', size=fs)

    train_len = len(known_y)
    all_y = np.concatenate([known_y, label_y])
    plt.plot(np.arange(len(all_y)), all_y, color='blue', marker='.')
    x = np.arange(train_len, len(all_y))
    plt.plot(x, predict_y, color='red', marker='.')
    connected = np.stack([known_y[-1], predict_y[0]])
    plt.plot(np.arange(train_len - 1, train_len + 1),
             connected, color='red')
    plt.legend(loc='best')
    plt.savefig(path)
    plt.clf()


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------
def evaluate_sets(model, generators, config, result_dir, test_idxs,
                  val_idxs, train_idxs, dataset):
    os.makedirs(result_dir, exist_ok=True)
    all_rows = []
    test_summary = {}

    for set_name, generator in generators.items():
        if generator is None:
            continue
        print(f'--- {set_name} ---')
        losses, pccs, predict_ys, label_ys, known_ys = [], [], [], [], []
        idxs = {'train': train_idxs, 'val': val_idxs, 'test': test_idxs}
        set_dir = os.path.join(result_dir, set_name)
        os.makedirs(set_dir, exist_ok=True)

        for idx, item in enumerate(generator.get_item()):
            input_x = item[0][0]
            original_label_y = item[-1]
            delay_output, _ = model.model.predict(input_x)
            predict_y = utils.get_y_from_matrix(
                config, delay_output[0].T, weighted=False
            )
            known_y = input_x[0, :, config.Y_IDX]
            label_y = original_label_y[0]

            loss = float(np.sqrt(np.mean(np.square(label_y - predict_y))))
            min_len = min(len(label_y), len(predict_y))
            label_y_cmp = label_y[:min_len]
            pred_y_cmp = predict_y[:min_len]
            pcc, p_value = pearsonr(label_y_cmp, pred_y_cmp)

            known_ys.append(known_y)
            predict_ys.append(predict_y)
            label_ys.append(label_y)
            losses.append(loss)
            pccs.append(pcc)

            if set_name == 'test':
                draw_pic(
                    known_y, label_y, predict_y, loss, pcc,
                    path=os.path.join(set_dir, f'{idx}.png'),
                    title=f'{dataset} sample {idx}',
                )
                details_dir = os.path.join(set_dir, 'details')
                os.makedirs(details_dir, exist_ok=True)
                pd.DataFrame({
                    'time_step': np.arange(len(label_y)),
                    'true_value': label_y,
                    'pred_value': predict_y,
                }).to_csv(os.path.join(details_dir, f'sample_{idx}.csv'),
                          index=False)
                with open(os.path.join(details_dir, f'sample_{idx}.json'),
                          'w') as f:
                    json.dump({
                        'index': idx,
                        'known_y': known_y.tolist(),
                        'true_y': label_y.tolist(),
                        'pred_y': predict_y.tolist(),
                        'rmse': loss,
                        'pcc': float(pcc),
                    }, f, indent=2)

            if set_name == 'test':
                all_rows.append({
                    'set': set_name,
                    'sample_index': idx,
                    'time_index': int(idxs[set_name][idx]),
                    'known_y': known_y.tolist(),
                    'true_y': label_y.tolist(),
                    'pred_y': predict_y.tolist(),
                    'rmse': loss,
                    'pcc': float(pcc),
                    'p_value': float(p_value),
                })

        if set_name == 'test' and losses:
            test_summary = {
                'avg_rmse': float(np.mean(losses)),
                'avg_pcc': float(np.mean(pccs)),
                'best_samples': {
                    'lowest_rmse': int(np.argmin(losses)),
                    'highest_pcc': int(np.argmax(pccs)),
                },
                'prediction_length': int(len(predict_ys[0])),
            }
        if set_name == 'train':
            with open(os.path.join(result_dir, 'train_results.pkl'), 'wb') as f:
                pickle.dump({
                    'known_ys': known_ys,
                    'label_ys': label_ys,
                    'predict_ys': predict_ys,
                    'rmses': losses,
                    'mean_rmse': float(np.mean(losses)),
                    'pccs': pccs,
                    'mean_pcc': float(np.mean(pccs)),
                }, f)

        print(f'mean RMSE: {np.mean(losses):.4f}, mean PCC: {np.mean(pccs):.4f}')

    return all_rows, test_summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=str, default='lorenz96',
                        choices=['lorenz96', 'lorenz_time_invariant', 'ks'])
    parser.add_argument('--weights', type=str, required=True,
                        help='Path to trained .h5 weights file')
    parser.add_argument('--result_dir', type=str, default='logs/results')
    parser.add_argument('--gpu', action='store_true')
    args = parser.parse_args()

    if args.gpu:
        for gpu in tf.config.experimental.list_physical_devices('GPU'):
            tf.config.experimental.set_memory_growth(gpu, True)

    tf.keras.backend.clear_session()

    config = load_config(args.dataset)
    config.BATCH_SIZE = 1

    data = load_data(config, args.dataset)
    total_length = len(data)
    train_idxs, val_idxs, test_idxs = (
        data_processing.get_data_idxs_as_predict_idx_no_overlap(
            total_length=total_length,
            train_len=config.TRAIN_LEN,
            embedding_len=config.EMBEDDING_LEN,
            rate=1,
            interval=60,
        )
    )

    data, y = data_processing.add_noise(data, config)

    train_gen = st_delay_model.DataGeneratorForLengthCmp(
        data, y, train_idxs, config
    )
    val_gen = (None if val_idxs is None
               else st_delay_model.DataGeneratorForLengthCmp(
                   data, y, val_idxs, config))
    test_gen = st_delay_model.DataGeneratorForLengthCmp(
        data, y, test_idxs, config
    )

    model = st_delay_model.STDelayModel(
        config, mode='evaluation', log_dir_suffix=config.name
    )
    model.load_weights(args.weights)

    result_dir = os.path.join(args.result_dir, config.name)
    rows, summary = evaluate_sets(
        model,
        {'train': train_gen, 'val': val_gen, 'test': test_gen},
        config, result_dir, test_idxs, val_idxs, train_idxs,
        args.dataset,
    )

    os.makedirs(result_dir, exist_ok=True)
    pd.DataFrame(rows).to_excel(
        os.path.join(result_dir, 'prediction_results.xlsx'), index=False
    )
    with open(os.path.join(result_dir, 'summary.json'), 'w') as f:
        json.dump(summary, f, indent=2)
    print('Evaluation done:', result_dir)


if __name__ == '__main__':
    main()