from p3prod.ledger import AcceptedSeedStream


def test_seed_ledger_stream_uses_last_row_and_counts_trailing(tmp_path):
    path = tmp_path / "seeds.csv"
    path.write_text(
        "\n".join(
            [
                "# Track_index,Seed_index,Pos_x,Pos_y,Pos_z",
                "0,0,1,1,1",
                "0,1,2,2,2",
                "1,0,3,3,3",
                "2,0,4,4,4",
            ]
        ),
        encoding="utf-8",
    )
    with AcceptedSeedStream(str(path), 2) as stream:
        first = stream.next_for_track(0)
        second = stream.next_for_track(1)
        diagnostics = stream.finish()
    assert first.seed_index == 1
    assert first.xyz == (2.0, 2.0, 2.0)
    assert second.track_index == 1
    assert diagnostics["raw_row_count"] == 4
    assert diagnostics["accepted_row_count"] == 2
    assert diagnostics["repeated_accepted_index_rows"] == 1
    assert diagnostics["trailing_rejected_attempt_rows"] == 1
    assert diagnostics["discarded_rejected_attempt_rows"] == 2
