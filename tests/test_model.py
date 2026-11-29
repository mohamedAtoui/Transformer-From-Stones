import pytest
import torch
from model import MultiHeadAttentionBlock, PositionEncoding, build_transformer
from train import causal_mask, make_data


def test_forward_backward_and_causal_independence():
    torch.manual_seed(2)
    torch.set_num_threads(1)
    model = build_transformer(12, 12, 4, 4, d_model=16, N=1, h=4, dropout=0.0, d_ff=32)
    src = torch.tensor([[2, 3, 4, 5]])
    first, second = torch.tensor([[1, 2, 3, 4]]), torch.tensor([[1, 2, 8, 9]])
    encoded = model.encode(src, None)
    a = model.project(model.decode(encoded, None, first, causal_mask(4)))
    b = model.project(model.decode(encoded, None, second, causal_mask(4)))
    assert a.shape == (1, 4, 12)
    torch.testing.assert_close(a[:, :2], b[:, :2])
    (-a[:, :, 3].mean()).backward()
    assert all(
        p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()
    )


def test_attention_matches_manual_masked_average():
    q = torch.zeros(1, 1, 3, 2)
    v = torch.tensor([[[[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]]])
    result, weights = MultiHeadAttentionBlock.attention(q, q, v, causal_mask(3), None)
    torch.testing.assert_close(
        result, torch.tensor([[[[1.0, 2.0], [2.0, 3.0], [3.0, 4.0]]]])
    )
    assert torch.equal(weights.triu(1), torch.zeros_like(weights))
    with pytest.raises(ValueError, match="unmasked"):
        MultiHeadAttentionBlock.attention(q, q, v, torch.zeros(3, 3), None)


def test_position_encoding_odd_width_and_bounds():
    pe = PositionEncoding(5, 4, 0.0)
    assert torch.isfinite(pe(torch.zeros(2, 4, 5))).all()
    with pytest.raises(ValueError):
        pe(torch.zeros(1, 5, 5))


def test_training_and_test_sequences_do_not_overlap():
    train = make_data(4, 100)
    test = make_data(5, 50, map(tuple, train.tolist()))
    assert not (set(map(tuple, train.tolist())) & set(map(tuple, test.tolist())))
