import 'dart:convert';
import 'dart:io';
import 'dart:math' as math;
import 'dart:typed_data';

import 'package:flutter_test/flutter_test.dart';
import 'package:ryo/core/aqa/aqa_session.dart';
import 'package:ryo/core/aqa/pose_buffer.dart';
import 'package:ryo/core/aqa/preprocess.dart';
import 'package:ryo/core/aqa/preprocess_spec.dart';
import 'package:ryo/core/aqa/rep_segmenter.dart';

SegmenterSpec _spec({
  bool inverted = false,
  double enter = 150,
  double bottom = 110,
  double exit = 155,
  double? rest,
}) =>
    SegmenterSpec(
      signal: 'mean_knee',
      inverted: inverted,
      startDown: false,
      enterDeg: enter,
      bottomDeg: bottom,
      exitDeg: exit,
      minRepMs: 800,
      maxRepMs: 10000,
      restDeg: rest,
    );

/// [reps] cosine dips from [hi] to [lo], each [repMs] long, with [restMs] of rest between, at 30 fps.
List<(int, double)> _trace(int reps, double hi, double lo,
    {int repMs = 2000, int restMs = 1000}) {
  final out = <(int, double)>[];
  var t = 0;
  for (var r = 0; r < reps; r++) {
    for (var i = 0; i < restMs ~/ 33; i++) {
      out.add((t, hi));
      t += 33;
    }
    for (var i = 0; i <= repMs ~/ 33; i++) {
      final ph = i / (repMs / 33);
      out.add((t, hi - (hi - lo) * 0.5 * (1 - math.cos(2 * math.pi * ph))));
      t += 33;
    }
  }
  for (var i = 0; i < 30; i++) {
    out.add((t, hi));
    t += 33;
  }
  return out;
}

List<RepWindow> _run(RepSegmenter s, List<(int, double)> trace) => [
      for (final (t, v) in trace)
        if (s.update(t, v) case final w?) w,
    ];

void main() {
  test('squat: counts 5 reps of a falling knee angle', () {
    final reps = _run(RepSegmenter(_spec()), _trace(5, 175, 80));
    expect(reps.length, 5);
    for (final w in reps) {
      expect(w.durationMs,
          inInclusiveRange(2000, 3200)); // movement + lead + settle
    }
    expect(reps.map((w) => w.index).toList(), [1, 2, 3, 4, 5]);
  });

  test('a shallow dip that never reaches the bottom is not a rep', () {
    expect(_run(RepSegmenter(_spec()), _trace(3, 175, 130)), isEmpty);
  });

  test('inverted (shoulder abduction): counts rising-angle reps', () {
    final s =
        RepSegmenter(_spec(inverted: true, enter: 40, bottom: 110, exit: 35));
    // angle rises from 20 to 160 and back: negate a dip trace
    final trace = [for (final (t, v) in _trace(4, -20, -160)) (t, -v)];
    expect(_run(s, trace).length, 4);
  });

  test('sit-to-stand: seated start, knee extends then returns', () {
    final s =
        RepSegmenter(_spec(inverted: true, enter: 110, bottom: 150, exit: 105));
    final trace = [for (final (t, v) in _trace(3, -90, -175)) (t, -v)];
    expect(_run(s, trace).length, 3);
  });

  test('back-to-back reps without a pause are each counted', () {
    final reps = _run(RepSegmenter(_spec()), _trace(4, 175, 80, restMs: 0));
    expect(reps.length, 4);
  });

  test('low-confidence frames (null) hold the state', () {
    final s = RepSegmenter(_spec());
    final trace = _trace(2, 175, 80);
    final reps = <RepWindow>[];
    for (var i = 0; i < trace.length; i++) {
      final (t, v) = trace[i];
      final w = s.update(t, i % 4 == 0 ? null : v);
      if (w != null) reps.add(w);
    }
    expect(reps.length, 2);
  });

  test('the window starts at the rest pose before the movement', () {
    final reps = _run(RepSegmenter(_spec()), _trace(1, 175, 80, restMs: 1000));
    // rest lasts ~990 ms and the dip starts right after: the window must begin
    // inside that rest, i.e. include the standing start pose
    expect(reps.single.startMs, lessThan(990));
    expect(reps.single.startMs, greaterThanOrEqualTo(600));
  });

  group('side view', () {
    // Shared joints: 0/1 shoulders, 2/3 elbows, 4/5 wrists, 6/7 hips, 8/9 knees, 10/11 ankles.
    Float64List squatPose(double kneeDeg) {
      final p = Float64List(36);
      void set(int j, double x, double y) {
        p[j * 3] = x;
        p[j * 3 + 1] = y;
      }

      final a = kneeDeg * math.pi / 180;
      for (final s in [0, 1]) {
        set(0 + s, 0, 2); // shoulder
        set(2 + s, 0, 1.6);
        set(4 + s, 0, 1.2);
        set(6 + s, 0, 1); // hip
        set(8 + s, 0, 0); // knee
        set(10 + s, math.sin(a),
            math.cos(a)); // ankle at kneeDeg from the thigh
      }
      return p;
    }

    test('mean_knee uses the visible leg when the far leg is hidden', () {
      final conf = Float64List.fromList(List.filled(12, 0.9));
      final both = segmenterSignal('mean_knee', squatPose(120), conf)!;
      conf[9] = 0.1; // far knee hidden
      conf[3] = conf[5] = 0.1; // far arm hidden
      final one = segmenterSignal('mean_knee', squatPose(120), conf)!;
      expect(one, closeTo(120, 1e-6));
      expect(both, closeTo(120, 1e-6));
      conf[8] = 0.1; // both knees hidden
      expect(segmenterSignal('mean_knee', squatPose(120), conf), isNull);
    });

    test('missingMask with per-exercise quality groups', () {
      const squat = [
        [
          [0, 6, 8, 10],
          [1, 7, 9, 11],
        ],
      ];
      final full = List<double>.filled(12, 0.9);
      final side = [...full]
        ..[3] = 0.1
        ..[5] = 0.1
        ..[9] = 0.1
        ..[11] = 0.1;
      final none = [...full]
        ..[8] = 0.1
        ..[9] = 0.1;
      final conf = [full, side, none];
      expect(missingMask(conf, 3, 0.5), [false, true, true]);
      expect(missingMask(conf, 3, 0.5, quality: squat), [false, false, true]);
    });
  });

  group('adaptive thresholds', () {
    test('a compressed angle range (standing reads 120) is still counted', () {
      // Fixed thresholds never see the person "at rest" (> 155) and count nothing.
      expect(_run(RepSegmenter(_spec()), _trace(5, 120, 30)), isEmpty);
      final reps = _run(RepSegmenter(_spec(rest: 175)), _trace(5, 120, 30));
      expect(reps.length, 5);
    });

    test('a normal range keeps the spec thresholds', () {
      final s = RepSegmenter(_spec(rest: 175));
      expect(_run(s, _trace(5, 178, 80)).length, 5);
      final (enter, bottom, exit) = s.thresholdsDeg;
      expect([enter, bottom, exit], [150, 110, 155]);
      // A shallow dip is still not a rep.
      expect(_run(RepSegmenter(_spec(rest: 175)), _trace(3, 175, 130)), isEmpty);
    });

    test('a single-frame spike does not start a rep', () {
      final trace = [
        for (var i = 0; i < 60; i++) (i * 33, i == 30 ? 40.0 : 175.0),
      ];
      expect(_run(RepSegmenter(_spec(rest: 175)), trace), isEmpty);
    });

    test('one high reading before standing lower does not merge the reps', () {
      // Phone test, 4 Dec 2026: a 174 deg reading while walking into place, then the
      // person stands at 156 deg (side view). Exit = 174 - 15 = 159 was never reached,
      // so the first squats merged and timed out. The steady-hold rule ends each rep.
      final spec = _spec(enter: 155, bottom: 140, exit: 160, rest: 175);
      final trace = [
        for (var i = 0; i < 3; i++) (i * 33, 174.0),
        for (final (t, v) in _trace(5, 156, 30, restMs: 1500)) (t + 100, v),
      ];
      expect(_run(RepSegmenter(spec), trace).length, 5);
    });

    test('inverted with a raised rest (arm rests at 40 deg)', () {
      final s = RepSegmenter(_spec(inverted: true, enter: 40, bottom: 110, exit: 35, rest: 15));
      final trace = [for (final (t, v) in _trace(4, -45, -170)) (t, -v)];
      expect(_run(s, trace).length, 4);
    });
  });

  group('shallow reps', () {
    test('a shallow dip is a rep only when the spec asks for it', () {
      final trace = _trace(4, 165, 145, repMs: 1000, restMs: 1500);
      expect(_run(RepSegmenter(_spec(enter: 140, bottom: 110, exit: 155, rest: 175)), trace), isEmpty);
      final s = RepSegmenter(SegmenterSpec.fromJson({
        'signal': 'mean_knee', 'inverted': false, 'start': 'up', 'enter_deg': 140, 'bottom_deg': 110,
        'exit_deg': 155, 'min_rep_ms': 800, 'max_rep_ms': 10000, 'rest_deg': 175, 'shallow_deg': 10,
      }));
      final reps = _run(s, trace);
      expect(reps.length, 4);
      expect(reps.every((w) => w.shallow), isTrue);
    });

    test('phone squat sessions count like the Python twin', () {
      // test/fixtures/segmenter: two real sessions (4 Dec 2026), the logged knee signal
      // and the windows rehab/segmenter.py finds in it (2 + 8 full reps, 9 shallow).
      final fx = jsonDecode(File('test/fixtures/segmenter/phone_squat_2026-12-04.json').readAsStringSync())
          as Map<String, dynamic>;
      final spec = SegmenterSpec.fromJson(fx['segmenter'] as Map<String, dynamic>);
      for (final sess in fx['sessions'] as List) {
        final s = RepSegmenter(spec);
        final got = <List<Object>>[];
        for (final p in sess['trace'] as List) {
          final w = s.update((p[0] as num).toInt(), (p[1] as num?)?.toDouble());
          if (w != null) got.add([w.startMs, w.endMs, w.index, w.shallow]);
        }
        expect(got, sess['windows'], reason: sess['name'] as String);
      }
    });
  });

  test('bodyMotion: a bob lowers the hips; jitter does not; walking travels (twin of rehab.segmenter.body_motion)', () {
    PoseWindow win(double Function(int i) dy, {double Function(int i)? dx, double c = 1}) {
      final joints = <Float64List>[], conf = <List<double>>[], t = <double>[];
      for (var i = 0; i < 40; i++) {
        final j = Float64List(36);
        for (var k = 0; k < 12; k++) {
          j[k * 3] = dx?.call(i) ?? 0;
          j[k * 3 + 1] = (k < 2 ? 1.0 : 0.0) + dy(i);
        }
        joints.add(j);
        conf.add(List.filled(12, c));
        t.add(i * 33.0);
      }
      return PoseWindow(joints: joints, conf: conf, tMs: t, startMs: 0);
    }
    double bob(int i) => i >= 20 && i < 30 ? -0.25 : 0;
    expect(bodyMotion(win((_) => 0), 15 * 33.0, 0.5)!.drop, closeTo(0, 1e-9));
    final m = bodyMotion(win(bob), 15 * 33.0, 0.5)!;
    expect(m.drop, closeTo(0.25, 1e-9));
    expect(m.sideways, closeTo(0, 1e-9));
    expect(bodyMotion(win(bob, dx: (i) => i / 39), 15 * 33.0, 0.5)!.sideways, closeTo(1, 1e-9));
    expect(bodyMotion(win((_) => 0, c: 0), 15 * 33.0, 0.5), isNull);
  });
}
