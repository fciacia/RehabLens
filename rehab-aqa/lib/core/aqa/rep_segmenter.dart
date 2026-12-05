// rep_segmenter.dart
// Finds the start and end of each repetition from one driving joint angle
// (plan D5, Phase 5.2). A small hysteresis state machine configured by the
// spec's `segmenter` block; ml/scripts/31_segmenter_sim.py is its Python twin
// for tuning the thresholds on REHAB24-6 (M4).
//
// Non-inverted (squat, lunge: the angle falls during the rep):
//   rest --(signal < enter)--> moving --(signal < bottom)--> bottom --(signal > exit)--> rep done
// Inverted (abduction, sit-to-stand: the angle rises) uses the same machine on -signal.
// The window runs from [leadMs] before the last rest frame (signal past exit) to
// [settleMs] after the return to rest (or the start of the next rep, if sooner),
// so it holds the start and end pose like the UI-PRMD training reps; normalisation
// and the delta channels use the start pose as reference.

import 'dart:math' as math;
import 'dart:typed_data';

import 'package:ryo/core/aqa/preprocess_spec.dart';

class RepWindow {
  const RepWindow(
      {required this.startMs, required this.endMs, required this.index, this.shallow = false});
  final int startMs;
  final int endMs;

  /// A dip that came back up without reaching the bottom threshold (spec shallow_deg).
  final bool shallow;

  /// 1-based repetition number in this session.
  final int index;
  int get durationMs => endMs - startMs;
}

enum SegState { rest, moving, bottom, settling }

// Shared-joint indices (spec order).
const _lSh = 0, _rSh = 1, _lEl = 2, _rEl = 3, _lHip = 6, _rHip = 7;
const _lKnee = 8, _rKnee = 9, _lAnk = 10, _rAnk = 11;

double _angle3(Float64List f, int a, int b, int c) {
  final u = [for (var k = 0; k < 3; k++) f[a * 3 + k] - f[b * 3 + k]];
  final v = [for (var k = 0; k < 3; k++) f[c * 3 + k] - f[b * 3 + k]];
  final cx = u[1] * v[2] - u[2] * v[1];
  final cy = u[2] * v[0] - u[0] * v[2];
  final cz = u[0] * v[1] - u[1] * v[0];
  final cross = math.sqrt(cx * cx + cy * cy + cz * cz);
  final dot = u[0] * v[0] + u[1] * v[1] + u[2] * v[2];
  return math.atan2(cross, dot) * 180.0 / math.pi;
}

/// Driving angle (degrees) of one frame, or null when its joints are not confident.
double? segmenterSignal(String signal, Float64List xyz, Float64List conf,
    {double minConf = 0.5}) {
  bool ok(List<int> js) => js.every((j) => conf[j] >= minConf);
  // Side view hides the far limbs, so the knee and shoulder signals use whichever
  // side is visible (both when both are).
  switch (signal) {
    case 'mean_knee':
      final legs = [
        if (ok([_lHip, _lKnee, _lAnk])) _angle3(xyz, _lHip, _lKnee, _lAnk),
        if (ok([_rHip, _rKnee, _rAnk])) _angle3(xyz, _rHip, _rKnee, _rAnk),
      ];
      if (legs.isEmpty) return null;
      return legs.reduce((a, b) => a + b) / legs.length;
    case 'front_knee':
      if (!ok([_lHip, _rHip, _lKnee, _rKnee, _lAnk, _rAnk])) return null;
      return math.min(_angle3(xyz, _lHip, _lKnee, _lAnk),
          _angle3(xyz, _rHip, _rKnee, _rAnk));
    case 'max_shoulder':
      final arms = [
        if (ok([_lSh, _lEl, _lHip])) _angle3(xyz, _lEl, _lSh, _lHip),
        if (ok([_rSh, _rEl, _rHip])) _angle3(xyz, _rEl, _rSh, _rHip),
      ];
      if (arms.isEmpty) return null;
      return arms.reduce(math.max);
  }
  throw ArgumentError('unknown segmenter signal $signal');
}

class RepSegmenter {
  RepSegmenter(this.spec,
      {this.leadMs = 350, this.settleMs = 400, this.baselineMs = 3000, this.holdMs = 700, this.holdBand = 6.0});

  final SegmenterSpec spec;

  /// Rest time kept before the movement starts (300 ms plus one frame for the median filter).
  final int leadMs;

  /// Rest time kept after the return, before the rep is reported.
  final int settleMs;

  /// Window over which the person's resting angle is tracked (adaptive thresholds).
  final int baselineMs;

  /// A steady hold this long (within [holdBand] degrees) between the bottom and exit
  /// thresholds counts as being back up. Catches a person standing still below the
  /// exit threshold, e.g. when one high reading while walking into place set the
  /// resting level too high (phone test, 4 Dec 2026: 3 of 5 squats merged and timed out).
  final int holdMs;
  final double holdBand;
  final _hold = <(int, double)>[];

  // Shallow reps (spec shallowDeg; squat): a dip of at least shallowDeg below the
  // resting level (median of the rest samples) that comes back up without reaching
  // the bottom is still a rep, so a too-shallow squat is judged, not ignored
  // (phone test, 4 Dec 2026). (startMs, min s, resting level).
  (int, double, double)? _dip;
  int? _fullEndMs; // end of the last full rep: no shallow dip starts right after one
  SegState state = SegState.rest;
  int count = 0;
  int? _restMs; // last time the signal was at rest (past the exit threshold)
  int? _startMs;
  int? _exitMs;
  double? lastSignal;

  // Median-of-3 over the raw signal, against single-frame landmark spikes.
  final _recent = <double>[];

  // Rest-phase samples (t, s) for the baseline; the baseline is their maximum.
  final _restSamples = <(int, double)>[];
  double? _base;

  // Work on s = signal (or -signal when inverted) so every comparison is "falls below".
  double _s(double deg) => spec.inverted ? -deg : deg;

  /// Thresholds in s-space: the spec's, lowered by the same margins below the person's
  /// own resting level when that reads lower than the nominal rest_deg. Never raised.
  double _thr(double deg) {
    final t = _s(deg);
    final rest = spec.restDeg, base = _base;
    if (rest == null || base == null) return t;
    return math.min(t, base - (_s(rest) - t));
  }

  double get _enter => _thr(spec.enterDeg);
  double get _bottom => _thr(spec.bottomDeg);
  double get _exit => _thr(spec.exitDeg);

  /// The current thresholds in degrees (enter, bottom, exit), for the UI and the log.
  (double, double, double) get thresholdsDeg {
    double d(double s) => spec.inverted ? -s : s;
    return (d(_enter), d(_bottom), d(_exit));
  }

  /// Un-counts the window just returned (the session found it was not a rep).
  void discardLast() {
    if (count > 0) count--;
  }

  void reset() {
    state = SegState.rest;
    count = 0;
    _restMs = null;
    _startMs = null;
    _exitMs = null;
    lastSignal = null;
    _recent.clear();
    _restSamples.clear();
    _base = null;
    _hold.clear();
    _dip = null;
    _fullEndMs = null;
  }

  double? _restLevel() {
    if (_restSamples.length < 10) return null;
    final v = [for (final e in _restSamples) e.$2]..sort();
    return v[v.length ~/ 2];
  }

  void _dipUpdate(int tMs, double s) {
    final d = spec.shallowDeg;
    if (d == null) return;
    final dip = _dip;
    if (dip == null) {
      final lvl = _restLevel();
      final quiet = _fullEndMs == null || tMs - _fullEndMs! >= spec.shallowGapMs;
      if (state == SegState.rest && quiet && lvl != null && s < lvl - d / 2) _dip = (tMs, s, lvl);
    } else if (s < dip.$2) {
      _dip = (dip.$1, s, dip.$3);
    }
  }

  RepWindow? _dipClose(int tMs) {
    final dip = _dip, d = spec.shallowDeg;
    _dip = null;
    if (dip == null || d == null) return null;
    final (start, mn, lvl) = dip;
    final dur = tMs - start;
    if (lvl - mn < d || dur < spec.shallowMinMs || dur > spec.maxRepMs) return null;
    count++;
    return RepWindow(startMs: start - leadMs, endMs: tMs, index: count, shallow: true);
  }

  RepWindow? _finish(int endMs) {
    final start = _startMs!;
    final dur = _exitMs! - start; // movement time, without the settle tail
    if (dur < spec.minRepMs || dur > spec.maxRepMs + leadMs) return null;
    count++;
    _fullEndMs = endMs;
    return RepWindow(startMs: start, endMs: endMs, index: count);
  }

  void _trackRest(int tMs, double s) {
    _restSamples.add((tMs, s));
    while (_restSamples.isNotEmpty && tMs - _restSamples.first.$1 > baselineMs) {
      _restSamples.removeAt(0);
    }
    _base = _restSamples.map((e) => e.$2).reduce(math.max);
  }

  /// Start time of a steady hold near the resting level, or null.
  int? _heldUp(int tMs, double s) {
    _hold.add((tMs, s));
    while (_hold.isNotEmpty && tMs - _hold.first.$1 > holdMs) {
      _hold.removeAt(0);
    }
    var mn = double.infinity, mx = -double.infinity;
    for (final e in _hold) {
      mn = math.min(mn, e.$2);
      mx = math.max(mx, e.$2);
    }
    if (tMs - _hold.first.$1 < holdMs * 0.9 || mn < (_bottom + _exit) / 2 || mx - mn > holdBand) return null;
    return _hold.first.$1;
  }

  /// Feed one frame's driving angle. Returns a window when a repetition just ended.
  RepWindow? update(int tMs, double? signalDeg) {
    if (signalDeg == null) {
      lastSignal = null; // nothing visible: show no angle, hold the state
      return null;
    }
    _recent.add(signalDeg);
    if (_recent.length > 3) _recent.removeAt(0);
    final sorted = [..._recent]..sort();
    final deg = sorted[sorted.length ~/ 2];
    lastSignal = deg;
    final s = _s(deg);
    if (state == SegState.rest) _trackRest(tMs, s);
    RepWindow? done;
    if (state == SegState.settling) {
      if (s < _enter) {
        done = _finish(tMs); // next rep already starting: close this one now
        state = SegState.rest;
      } else if (tMs - _exitMs! >= settleMs) {
        state = SegState.rest;
        _restMs = tMs;
        _trackRest(tMs, s);
        return _finish(tMs);
      } else {
        _restMs = tMs;
        return null;
      }
    }
    if (state == SegState.rest || state == SegState.moving) _dipUpdate(tMs, s);
    switch (state) {
      case SegState.rest:
        if (s >= _exit) _restMs = tMs;
        if (s < _enter) {
          state = SegState.moving;
          _startMs = (_restMs ?? tMs) - leadMs;
          _hold.clear();
        } else if (_dip != null && s >= _dip!.$3 - spec.shallowDeg! / 3) {
          done = _dipClose(tMs); // back up near the resting level: end of a shallow rep
        }
      case SegState.moving:
        if (s < _bottom) {
          state = SegState.bottom;
          _hold.clear();
          _dip = null;
        } else if (s >= _exit || _heldUp(tMs, s) != null) {
          // Went back up without reaching the bottom: at most a shallow rep (an open
          // dip closes once back near the resting level, above).
          state = SegState.rest;
          _restMs = tMs;
          if (s < _exit) {
            _restSamples.clear(); // resting level is lower than thought: re-estimate it
            _base = null;
          }
        }
      case SegState.bottom:
        final held = s >= _exit ? null : _heldUp(tMs, s);
        if (s >= _exit || held != null) {
          state = SegState.settling;
          _exitMs = held ?? tMs;
          if (held != null) {
            _restSamples.clear();
            _base = null;
          }
        }
      case SegState.settling:
        break; // handled above
    }
    if ((state == SegState.moving || state == SegState.bottom) &&
        _startMs != null &&
        tMs - _startMs! > spec.maxRepMs + leadMs) {
      state = SegState.rest; // stuck (e.g. sat down and stayed): drop it
      _dip = null;
    }
    return done;
  }
}
