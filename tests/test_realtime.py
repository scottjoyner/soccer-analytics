import numpy as np
import pandas as pd

from soccer_edge.realtime import (
    RealtimeDetector,
    RealtimeState,
    LiveMatchState,
    aggregate_window_state,
    LiveWinProbability,
    WinProbConfig,
    elo_drift_win_prob,
    TriggerEngine,
    TriggerConfig,
    evaluate_triggers,
)
from soccer_edge.video.detector import Detection


def _det(frame_idx, cls, x, conf=0.9):
    return Detection(frame_idx=frame_idx, class_name=cls, confidence=conf, x1=float(x), y1=500.0, x2=float(x) + 40, y2=540.0)


def _live_state(possession, territory, pressure, xt_proxy):
    return LiveMatchState(
        window_start=0, window_end=1, n_frames=1, n_player=11, n_ball=1,
        possession_share=possession, territory=territory, pressure_rate=pressure,
        xt_proxy=xt_proxy, ball_center_x=territory, ball_center_y=0.5,
    )


def test_realtime_state_matches_tracks_across_frames() -> None:
    st = RealtimeState()
    s1 = st.ingest(0, 0.0, [_det(0, "player", 100), _det(0, "ball", 120)])
    s2 = st.ingest(1, 0.5, [_det(1, "player", 115), _det(1, "ball", 135)])
    # Same player/ball should keep one track id across frames.
    assert s1[0].track_id == s2[0].track_id
    assert s1[1].track_id == s2[1].track_id
    assert len(st.ball_series) == 2
    assert st.review_queue == []  # conf 0.9 > review_threshold 0.4


def test_realtime_state_low_confidence_queue() -> None:
    st = RealtimeState(review_threshold=0.4, confidence_floor=0.25)
    st.ingest(0, 0.0, [_det(0, "player", 100, conf=0.35)])
    assert len(st.review_queue) == 1
    assert st.review_queue[0].confidence == 0.35


def test_realtime_state_throttle_skips_frames() -> None:
    st = RealtimeState(min_interval_seconds=1.0)
    st.ingest(0, 0.0, [_det(0, "player", 100)])
    skipped = st.ingest(1, 0.2, [_det(1, "player", 100)])
    assert skipped == []  # throttled
    kept = st.ingest(2, 1.5, [_det(2, "player", 100)])
    assert len(kept) == 1


def test_aggregate_window_state_basic() -> None:
    df = pd.DataFrame(
        [
            {"frame_idx": 0, "class_name": "player", "x1": 100, "y1": 500, "x2": 140, "y2": 540},
            {"frame_idx": 0, "class_name": "ball", "x1": 100, "y1": 500, "x2": 110, "y2": 510},
            {"frame_idx": 1, "class_name": "player", "x1": 900, "y1": 500, "x2": 940, "y2": 540},
            {"frame_idx": 1, "class_name": "ball", "x1": 900, "y1": 500, "x2": 910, "y2": 510},
        ]
    )
    live = aggregate_window_state(df, 0.0, 1.0, video_width=1920.0)
    assert live.n_player == 2
    assert live.n_ball == 2
    # Forward ball progress => positive xT proxy; territory in [0,1].
    assert live.xt_proxy > 0.0
    assert 0.0 <= live.territory <= 1.0
    assert 0.0 <= live.possession_share <= 1.0


def test_elo_drift_win_prob_sums_to_one() -> None:
    live = LiveMatchState(
        window_start=0, window_end=1, n_frames=1, n_player=1, n_ball=1,
        possession_share=0.8, territory=0.8, pressure_rate=0.5, xt_proxy=0.3,
        ball_center_x=0.8, ball_center_y=0.5,
    )
    p = elo_drift_win_prob(live, prior_home=0.5, prior_draw=0.2, prior_away=0.3)
    assert np.isclose(p.sum(), 1.0)
    assert p[0] > p[2]  # home dominates


def test_elo_drift_win_prob_stays_valid_when_one_side_dominates() -> None:
    # With default priors a fully dominant side used to produce a negative
    # probability for the other side (0.3 - 0.5 = -0.2).
    for signals in ((1.0, 1.0, 1.0, 1.0), (0.0, 0.0, 0.0, 0.0)):
        possession, territory, pressure, xt_proxy = signals
        live = LiveMatchState(
            window_start=0, window_end=1, n_frames=1, n_player=11, n_ball=1,
            possession_share=possession, territory=territory, pressure_rate=pressure,
            xt_proxy=xt_proxy, ball_center_x=territory, ball_center_y=0.5,
        )
        p = elo_drift_win_prob(live)
        assert np.isclose(p.sum(), 1.0)
        assert np.all(p >= 0.0) and np.all(p <= 1.0)


def test_elo_drift_win_prob_clips_dominant_side_before_normalizing() -> None:
    # Home raw = [1.0, 0.2, -0.2] and away raw = [0.0, 0.2, 0.8] with the
    # default priors. Negative mass must be clipped to zero before the sum is
    # used as the denominator, otherwise the vector cannot be a probability.
    home = elo_drift_win_prob(_live_state(1.0, 1.0, 1.0, 1.0))
    away = elo_drift_win_prob(_live_state(0.0, 0.0, 0.0, 0.0))
    assert np.allclose(home, [5.0 / 6.0, 1.0 / 6.0, 0.0])
    assert np.allclose(away, [0.0, 0.2, 0.8])
    assert home[2] >= 0.0 and away[0] >= 0.0


def test_elo_drift_win_prob_zero_drift_boundary_is_continuous() -> None:
    # A side's raw mass crossing zero from below must not make the result jump:
    # clipping at zero is the limit of an unclipped positive value approaching 0.
    dominant_home = _live_state(1.0, 1.0, 1.0, 1.0)
    exact = elo_drift_win_prob(dominant_home, prior_home=0.5, prior_draw=0.2, prior_away=0.5)
    below = elo_drift_win_prob(dominant_home, prior_home=0.5, prior_draw=0.2, prior_away=0.499)
    above = elo_drift_win_prob(dominant_home, prior_home=0.5, prior_draw=0.2, prior_away=0.501)
    assert np.allclose(exact, below)
    assert np.isclose(exact[2], 0.0)
    assert above[2] > 0.0

    dominant_away = _live_state(0.0, 0.0, 0.0, 0.0)
    exact = elo_drift_win_prob(dominant_away, prior_home=0.5, prior_draw=0.2, prior_away=0.5)
    below = elo_drift_win_prob(dominant_away, prior_home=0.499, prior_draw=0.2, prior_away=0.5)
    above = elo_drift_win_prob(dominant_away, prior_home=0.501, prior_draw=0.2, prior_away=0.5)
    assert np.allclose(exact, below)
    assert np.isclose(exact[0], 0.0)
    assert above[0] > 0.0

    for p in (exact, below, above):
        assert np.isclose(p.sum(), 1.0)
        assert np.all(p >= 0.0) and np.all(p <= 1.0)


def test_elo_drift_win_prob_zero_total_returns_uniform() -> None:
    # Everything clipped away (or a degenerate balanced state with zero priors)
    # must still return a valid probability vector rather than divide by zero.
    balanced = _live_state(0.5, 0.5, 0.0, 1.0)  # home_ev == away_ev
    for state, priors in (
        (balanced, (0.0, 0.0, 0.0)),
        (_live_state(1.0, 1.0, 1.0, 1.0), (-1.0, -1.0, -1.0)),
    ):
        p = elo_drift_win_prob(state, prior_home=priors[0], prior_draw=priors[1], prior_away=priors[2])
        assert np.allclose(p, 1.0 / 3.0)


def test_elo_drift_win_prob_valid_across_signal_and_prior_grid() -> None:
    signals = [
        (-0.1, -0.1, -0.1, -0.1),  # out-of-range inputs are clamped to [0, 1]
        (0.0, 0.0, 0.0, 0.0),
        (0.25, 0.75, 0.5, 0.2),
        (0.5, 0.5, 0.5, 0.5),
        (0.75, 0.25, 1.0, 0.8),
        (1.0, 1.0, 1.0, 1.0),
        (1.2, 1.2, 1.2, 1.2),
    ]
    priors = [(0.5, 0.2, 0.3), (0.9, 0.1, 0.0), (0.0, 0.1, 0.9), (0.5, 0.5, 0.0)]
    for values in signals:
        state = _live_state(*values)
        for prior_home, prior_draw, prior_away in priors:
            p = elo_drift_win_prob(state, prior_home=prior_home, prior_draw=prior_draw, prior_away=prior_away)
            assert p.shape == (3,)
            assert np.all(np.isfinite(p))
            assert np.isclose(p.sum(), 1.0)
            assert np.all(p >= 0.0) and np.all(p <= 1.0)


def test_live_win_probability_smoothing_valid_after_dominant_swings() -> None:
    wp = LiveWinProbability(WinProbConfig(method="elo", smoothing=0.5, min_observations=1))
    for state in (
        _live_state(1.0, 1.0, 1.0, 1.0),
        _live_state(1.0, 1.0, 1.0, 1.0),
        _live_state(0.0, 0.0, 0.0, 0.0),
        _live_state(0.0, 0.0, 0.0, 0.0),
    ):
        p = wp.update(state)
        assert np.isclose(p.sum(), 1.0)
        assert np.all(p >= 0.0) and np.all(p <= 1.0)
    assert np.isclose(wp.current.sum(), 1.0)
    assert wp.expected_winner() == "away"


def test_live_win_probability_smoothing_and_expected() -> None:
    wp = LiveWinProbability(WinProbConfig(method="elo", smoothing=0.5, min_observations=1))
    home_live = LiveMatchState(
        window_start=0, window_end=1, n_frames=1, n_player=1, n_ball=1,
        possession_share=0.8, territory=0.8, pressure_rate=0.4, xt_proxy=0.3,
        ball_center_x=0.8, ball_center_y=0.5,
    )
    p = wp.update(home_live)
    assert wp.expected_winner() == "home"
    assert p.shape == (3,)


def test_triggers_expected_winner_and_cooldown() -> None:
    engine = TriggerEngine(TriggerConfig(expected_winner_confidence=0.6, expected_winner_min_gap=0.1, cooldown_seconds=10.0))
    p_home = np.array([0.7, 0.15, 0.15])
    t1 = engine.observe(0.0, 1.0, p_home)
    assert len(t1) == 1
    assert t1[0].kind == "expected_winner"
    # Same side within cooldown -> no re-fire.
    t2 = engine.observe(2.0, 3.0, p_home)
    assert t2 == []
    # Side change re-fires.
    p_away = np.array([0.15, 0.15, 0.7])
    t3 = engine.observe(20.0, 21.0, p_away)
    assert any(t.kind == "expected_winner" and t.side == "away" for t in t3)


def test_triggers_momentum_and_comeback() -> None:
    cfg = TriggerConfig(momentum_window_seconds=100.0, momentum_min_shift=0.1, comeback_min_deficit=0.1)
    history = [
        (0.0, 1.0, np.array([0.2, 0.2, 0.6])),   # away dominant, home underdog
        (2.0, 3.0, np.array([0.2, 0.2, 0.6])),
        (20.0, 21.0, np.array([0.7, 0.15, 0.15])),  # home climbs back to favourite
    ]
    triggers = evaluate_triggers(history, cfg)
    kinds = {t.kind for t in triggers}
    assert "momentum" in kinds
    assert "comeback" in kinds
    assert any(t.side == "home" and t.kind == "comeback" for t in triggers)


def test_realtime_detector_calls_on_window(monkeypatch, tmp_path) -> None:
    class FakeDet:
        def __init__(self):
            self.i = 0

        def detect_frame(self, frame_idx, frame):
            self.i += 1
            x = 100.0 + (self.i * 50)
            return [
                _det(frame_idx, "player", x),
                _det(frame_idx, "ball", x),
            ]

    seen = []
    rt = RealtimeDetector(FakeDet(), window_seconds=1.0, on_window=lambda s, ws, we: seen.append((ws, we)))
    for f in range(6):
        rt.process_frame(None, timestamp_seconds=float(f) * 0.5)
    rt.flush()
    assert len(seen) >= 1  # at least one window closed
