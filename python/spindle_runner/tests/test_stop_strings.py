from spindle_runner.streaming import CompletionText, first_stop
from spindle_runner.tokenizer import FakeTokenizer


def test_incremental_stop_matches_prefix_decoding_with_split_utf8() -> None:
    tokenizer = FakeTokenizer()
    for stop in ("🏁!", "�", "x🏁", "x", "absent"):
        ids = list("prex🏁!post".encode())
        processor = CompletionText(tokenizer.incremental_decoder(), [stop])
        emitted = []
        for n, token in enumerate(ids, 1):
            delta, stopped = processor.push(token, terminal=n == len(ids))
            emitted.append(delta)
            decoded = tokenizer.decode(ids[:n])
            cut = first_stop(decoded, [stop])
            assert stopped == (cut is not None)
            if stopped or n == len(ids):
                assert "".join(emitted) == decoded[:cut]
                break


def test_incomplete_utf8_at_length_cap_is_flushed() -> None:
    tokenizer = FakeTokenizer()
    ids = list(b"a\xf0\x9f")
    processor = CompletionText(tokenizer.incremental_decoder(), ())
    parts = [processor.push(token, terminal=i == 2)[0] for i, token in enumerate(ids)]
    assert "".join(parts) == tokenizer.decode(ids)
