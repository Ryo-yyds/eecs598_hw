import torch

from eecs598.grad import rel_error
from transformers import DecoderBlock, EncoderBlock
import itertools


def fill_named_parameters(module: torch.nn.Module) -> None:
    for _, v in module.named_parameters():
        v.data.copy_(torch.linspace(-1.4, 1.3, steps=v.numel()).reshape(*v.shape))


def encoder_expected_case1() -> torch.Tensor:
    return torch.tensor(
        [
            [
                [0.00000, -0.31357, 0.69126, 0.00000],
                [0.42630, -0.25859, 0.72412, 3.87013],
                [0.00000, -0.31357, 0.69126, 3.89884],
                [0.47986, -0.30568, 0.69082, 3.90563],
            ],
            [
                [0.00000, -0.31641, 0.69000, 3.89921],
                [0.47986, -0.30568, 0.69082, 3.90563],
                [0.47986, -0.30568, 0.69082, 3.90563],
                [0.51781, -0.30853, 0.71598, 3.85171],
            ],
        ]
    )


def encoder_expected_case2() -> torch.Tensor:
    return torch.tensor(
        [
            [
                [0.42630, -0.00000, 0.72412, 3.87013],
                [0.49614, -0.31357, 0.00000, 3.89884],
                [0.47986, -0.30568, 0.69082, 0.00000],
                [0.51654, -0.32455, 0.69035, 3.89216],
            ],
            [
                [0.47986, -0.30568, 0.69082, 0.00000],
                [0.49614, -0.31357, 0.69126, 3.89884],
                [0.00000, -0.30354, 0.76272, 3.75311],
                [0.49614, -0.31357, 0.69126, 3.89884],
            ],
        ]
    )


def decoder_expected_case2() -> torch.Tensor:
    return torch.tensor(
        [
            [
                [0.46707, -0.31916, 0.66218, 3.95182],
                [0.00000, -0.31116, 0.66325, 0.00000],
                [0.44538, -0.32419, 0.64068, 3.98847],
                [0.49012, -0.31276, 0.68795, 3.90610],
            ],
            [
                [0.45800, -0.33023, 0.64106, 3.98324],
                [0.45829, -0.31487, 0.66203, 3.95529],
                [0.59787, -0.00000, 0.72361, 0.00000],
                [0.70958, -0.37051, 0.78886, 3.63179],
            ],
        ]
    )


def run_encoder_case(num_heads: int, emb_dim: int, feedforward_dim: int, dropout: float, expected: torch.Tensor, tag: str) -> None:
    n = 2
    k = 4
    x = torch.linspace(-0.4, 0.6, steps=n * k * emb_dim, requires_grad=True).reshape(n, k, emb_dim)

    torch.manual_seed(0)
    block = EncoderBlock(num_heads, emb_dim, feedforward_dim, dropout)
    fill_named_parameters(block)

    y = block(x)
    print(f"[{tag}] EncoderBlock rel_error: {rel_error(y, expected):.12f}")

    # Layer-wise debug for current forward implementation:
    # out1 = attn(x, x, x)
    # out2 = dropout(norm1(out1 + x))
    # out3 = ffn(out2)
    # y = dropout(norm2(out3 + out2))
    out1 = block.attention(x, x, x)
    out2_pre_drop = block.norm1(out1 + x)
    out2 = block.dropout(out2_pre_drop)
    out3 = block.feedforward(out2)
    y_manual = block.dropout(block.norm2(out3 + out2))

    print(f"[{tag}] out1 mean/std: {out1.mean().item():.6f} / {out1.std().item():.6f}")
    print(f"[{tag}] out2_pre_drop mean/std: {out2_pre_drop.mean().item():.6f} / {out2_pre_drop.std().item():.6f}")
    print(f"[{tag}] out2 zero ratio: {(out2 == 0).float().mean().item():.6f}")
    print(f"[{tag}] out3 mean/std: {out3.mean().item():.6f} / {out3.std().item():.6f}")
    print(f"[{tag}] y manual-vs-forward error: {rel_error(y_manual, y):.12f}")
    print(f"[{tag}] y-vs-expected sample[0,0]: pred={y[0,0].tolist()}, exp={expected[0,0].tolist()}")
    print()


def run_decoder_case2() -> None:
    n = 2
    num_heads = 2
    k1 = 4
    k2 = 4
    emb_dim = 4
    feedforward_dim = 4
    dropout = 0.2

    dec_inp = torch.linspace(-0.4, 0.6, steps=n * k1 * emb_dim, requires_grad=True).reshape(n, k1, emb_dim)
    enc_out = torch.linspace(-0.4, 0.6, steps=n * k2 * emb_dim, requires_grad=True).reshape(n, k2, emb_dim)

    expected = decoder_expected_case2()

    torch.manual_seed(0)
    block = DecoderBlock(num_heads, emb_dim, feedforward_dim, dropout)
    fill_named_parameters(block)

    y = block(dec_inp, enc_out)
    print(f"[decoder-case2] DecoderBlock rel_error: {rel_error(y, expected):.12f}")
    print(f"[decoder-case2] y-vs-expected sample[0,0]: pred={y[0,0].tolist()}, exp={expected[0,0].tolist()}")
    print()


def encoder_flow_probe() -> None:
    """
    Probe plausible encoder execution orders to identify which implementation
    order matches the course expected tensor.
    """
    expected = encoder_expected_case1()
    n, k, emb_dim = 2, 4, 4
    x = torch.linspace(-0.4, 0.6, steps=n * k * emb_dim, requires_grad=True).reshape(n, k, emb_dim)

    best = (1e9, None, None)
    for d1_before_norm, d2_before_norm, ff_on_postdrop in itertools.product([0, 1], [0, 1], [0, 1]):
        torch.manual_seed(0)
        block = EncoderBlock(num_heads=2, emb_dim=4, feedforward_dim=8, dropout=0.2)
        fill_named_parameters(block)

        out1 = block.attention(x, x, x)
        if d1_before_norm:
            tmp1 = block.norm1(x + block.dropout(out1))
            out2 = tmp1
        else:
            tmp1 = block.norm1(x + out1)
            out2 = block.dropout(tmp1)

        ff_in = out2 if ff_on_postdrop else tmp1
        out3 = block.feedforward(ff_in)

        if d2_before_norm:
            y = block.norm2(ff_in + block.dropout(out3))
            y = block.dropout(y)
        else:
            y = block.dropout(block.norm2(out3 + ff_in))

        err = rel_error(y, expected)
        if err < best[0]:
            best = (err, (d1_before_norm, d2_before_norm, ff_on_postdrop), y)

    err, flags, y = best
    print("[encoder-flow-probe] best rel_error:", f"{err:.12f}")
    print(
        "[encoder-flow-probe] flags (d1_before_norm, d2_before_norm, ff_on_postdrop):",
        flags,
    )
    print(
        "[encoder-flow-probe] sample[0,0]:",
        y[0, 0].tolist(),
        "vs",
        expected[0, 0].tolist(),
    )
    print()


def decoder_flow_probe() -> None:
    """
    Probe plausible decoder execution orders for mask/dropout placement.
    """
    expected = decoder_expected_case2()
    n, k, emb_dim = 2, 4, 4
    dec_inp = torch.linspace(-0.4, 0.6, steps=n * k * emb_dim, requires_grad=True).reshape(n, k, emb_dim)
    enc_out = torch.linspace(-0.4, 0.6, steps=n * k * emb_dim, requires_grad=True).reshape(n, k, emb_dim)

    best = (1e9, None, None)
    for d1_before_norm, d2_before_norm, d3_before_norm, use_auto_mask in itertools.product(
        [0, 1], [0, 1], [0, 1], [0, 1]
    ):
        torch.manual_seed(0)
        block = DecoderBlock(num_heads=2, emb_dim=4, feedforward_dim=4, dropout=0.2)
        fill_named_parameters(block)

        mask = None
        if not use_auto_mask:
            # Explicit causal mask with same shape as expected call path.
            mask = torch.triu(torch.ones((k, k), dtype=torch.bool), diagonal=1).unsqueeze(0).expand(n, k, k)

        out1 = block.attention_self(dec_inp, dec_inp, dec_inp, mask)
        if d1_before_norm:
            tmp2 = block.norm1(dec_inp + block.dropout(out1))
            out2 = tmp2
        else:
            tmp2 = block.norm1(dec_inp + out1)
            out2 = block.dropout(tmp2)

        out3 = block.attention_cross(out2, enc_out, enc_out)
        if d2_before_norm:
            tmp4 = block.norm2(out2 + block.dropout(out3))
            out4 = tmp4
        else:
            tmp4 = block.norm2(out2 + out3)
            out4 = block.dropout(tmp4)

        out5 = block.feed_forward(out4)
        if d3_before_norm:
            y = block.norm3(out4 + block.dropout(out5))
            y = block.dropout(y)
        else:
            y = block.dropout(block.norm3(out4 + out5))

        err = rel_error(y, expected)
        if err < best[0]:
            best = (err, (d1_before_norm, d2_before_norm, d3_before_norm, use_auto_mask), y)

    err, flags, y = best
    print("[decoder-flow-probe] best rel_error:", f"{err:.12f}")
    print(
        "[decoder-flow-probe] flags (d1_before_norm, d2_before_norm, d3_before_norm, use_auto_mask):",
        flags,
    )
    print(
        "[decoder-flow-probe] sample[0,0]:",
        y[0, 0].tolist(),
        "vs",
        expected[0, 0].tolist(),
    )
    print()


if __name__ == "__main__":
    print("=== Encoder/Decoder Block Debug ===")
    run_encoder_case(
        num_heads=2,
        emb_dim=4,
        feedforward_dim=8,
        dropout=0.2,
        expected=encoder_expected_case1(),
        tag="encoder-case1",
    )
    run_encoder_case(
        num_heads=1,
        emb_dim=4,
        feedforward_dim=8,
        dropout=0.2,
        expected=encoder_expected_case2(),
        tag="encoder-case2",
    )
    run_decoder_case2()
    encoder_flow_probe()
    decoder_flow_probe()
