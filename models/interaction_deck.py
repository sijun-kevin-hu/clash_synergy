"""Permutation-invariant within-deck synergy and opposing-deck counter encoders."""
from torch import nn

from models.independent_deck import IndependentDeckNet, count_parameters

MODES = ('independent', 'self', 'cross', 'full')


class AttentionBlock(nn.Module):
    def __init__(self, width, heads, ff_hidden, dropout):
        super().__init__()
        self.attention = nn.MultiheadAttention(width, heads, dropout=dropout, batch_first=True)
        self.attention_norm = nn.LayerNorm(width)
        self.ff = nn.Sequential(nn.Linear(width, ff_hidden), nn.ReLU(),
                                nn.Dropout(dropout), nn.Linear(ff_hidden, width))
        self.ff_norm = nn.LayerNorm(width)
        self.dropout = nn.Dropout(dropout)

    def forward(self, query, context):
        attended, _ = self.attention(query, context, context, need_weights=False)
        hidden = self.attention_norm(query + self.dropout(attended))
        return self.ff_norm(hidden + self.dropout(self.ff(hidden)))


class InteractionDeckNet(IndependentDeckNet):
    def __init__(self, attention_mode='full', attention_heads=4, ff_hidden=128,
                 attention_layers=1, **kwargs):
        if attention_mode not in MODES:
            raise ValueError(f'attention_mode must be one of {MODES}.')
        super().__init__(**kwargs)
        if min(attention_heads, ff_hidden, attention_layers) < 1:
            raise ValueError('Attention sizes must be positive.')
        if self.encoder_out % attention_heads:
            raise ValueError('encoder_out must be divisible by attention_heads.')
        self.attention_mode = attention_mode
        def blocks(enabled):
            return nn.ModuleList([
                AttentionBlock(self.encoder_out, attention_heads, ff_hidden, self.dropout_p)
                for _ in range(attention_layers if enabled else 0)
            ])
        self.self_blocks = blocks(attention_mode in ('self', 'full'))
        self.cross_blocks = blocks(attention_mode in ('cross', 'full'))

    def encode_decks(self, card_ids, levels):
        first, second = [self.encode_cards(card_ids[:, side], levels[:, side]) for side in (0, 1)]
        for block in self.self_blocks:
            first, second = block(first, first), block(second, second)
        for block in self.cross_blocks:
            # Both directions read the same pre-update state; weights are shared.
            first, second = block(first, second), block(second, first)
        return [first.mean(dim=1), second.mean(dim=1)]


def build_model(architecture, model_type='independent'):
    if model_type == 'independent':
        return IndependentDeckNet(**architecture)
    if model_type == 'interaction':
        return InteractionDeckNet(**architecture)
    raise ValueError(f'Unknown model type: {model_type}')


def match_independent_capacity(architecture, attention):
    """Widen the used prediction head, keeping embedding/card representations fixed."""
    target = count_parameters(InteractionDeckNet(**architecture, **attention, attention_mode='full'))
    current = count_parameters(IndependentDeckNet(**architecture))
    per_hidden_unit = 2 * architecture['encoder_out'] + architecture['player_stat_dim'] + 2
    width = max(1, round(architecture['mlp_hidden'] + (target - current) / per_hidden_unit))
    matched = dict(architecture, mlp_hidden=width)
    actual = count_parameters(IndependentDeckNet(**matched))
    if abs(actual - target) / target > 0.1:
        raise ValueError('Could not match independent capacity within 10%.')
    return matched, target
