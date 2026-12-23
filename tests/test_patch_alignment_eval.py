"""The alignment protocol must be able to tell a patcher apart from chance."""

import os
import sys

sys.path.append(os.path.join(os.path.dirname(__file__), "..", "morpheme_alignment"))

from patch_alignment_eval import (  # noqa: E402
    evaluate,
    gold_boundaries,
    match_count,
    snap,
    stride_pick,
)

SENT = "घरात मुले खेळतात"


def seg(word):
    # Suffix split: stem + last two code points, as an analyzer would.
    return [word[:-2], word[-2:]] if len(word) > 3 else [word]


def gold():
    return gold_boundaries(SENT, str.split, seg)


def test_matching_is_one_to_one():
    # Two predictions next to one gold boundary count once, not twice.
    assert match_count({10, 11}, {10}, tolerance=3) == 1
    assert match_count({10}, {10, 11}, tolerance=3) == 1
    assert match_count({9}, {10}, tolerance=0) == 0


def test_gold_is_intra_word_only():
    g = gold()
    assert g.morph and g.morph <= g.inside()
    assert not g.morph & g.word_boundaries()


def test_a_respelled_analysis_contributes_nothing():
    g = gold_boundaries("abcdef", str.split, lambda w: ["abX", "def"])
    assert g.morph == set() and g.unsegmentable == 1


def test_snap_maps_mid_character_offsets_to_their_character():
    g = gold()
    assert snap({1, 2, 3, 5}, g.char_starts, len(SENT.encode())) == {0, 3}


def test_stride_matches_density():
    assert len(stride_pick(list(range(20)), 5)) == 5


def test_an_oracle_patcher_beats_matched_baselines_and_word_splits_do_not_count():
    g = gold()
    oracle = sorted(g.morph | g.word_boundaries())
    words_only = sorted(g.word_boundaries())
    res = evaluate(
        [SENT] * 30, [g] * 30, {1.0: [oracle] * 30, 2.0: [words_only] * 30},
        n_random=3, n_bootstrap=200,
    )
    oracle_row = res["thresholds"]["1"]["by_tolerance"]["0"]
    assert oracle_row["entropy"]["f1"] == 1.0
    assert oracle_row["entropy"]["f1"] > oracle_row["random_matched"]["f1"]
    assert oracle_row["entropy_vs_random"]["ci95"][0] >= 0
    # Splitting only at spaces earns nothing on the intra-word task.
    words_row = res["thresholds"]["2"]["by_tolerance"]["0"]
    assert words_row["entropy"]["f1"] == 0.0
    assert words_row["word_boundaries_entropy"]["recall"] > 0.5
