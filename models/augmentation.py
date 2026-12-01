"""Swap both decks, pre-match statistics, missingness, and the outcome together."""
import torch


def swap_sides(card_ids, levels, labels, stats=None, transform=None):
    swapped = None
    if stats is not None:
        if transform is None:
            raise ValueError('Swapping normalized statistics requires their saved transform.')
        width = transform['standardized_columns']
        mean = stats.new_tensor(transform['mean'])
        std = stats.new_tensor(transform['std'])
        raw = stats.clone()
        raw[:, :width] = raw[:, :width] * std + mean
        swapped = raw[:, [1, 0, 2, 4, 3, 6, 5, 8, 7]].clone()
        swapped[:, 2] *= -1
        # Imputation is side-specific. Reimpute missing values in their new side.
        for column, flag, name in ((5, 7, 'p1_prior_observed_win_rate'),
                                   (6, 8, 'p2_prior_observed_win_rate')):
            swapped[:, column] = torch.where(swapped[:, flag].bool(),
                swapped.new_tensor(transform['impute'][name]), swapped[:, column])
        swapped[:, :width] = (swapped[:, :width] - mean) / std
    return card_ids.flip(1), levels.flip(1), 1 - labels, swapped
