// form_demo.dart
// Shown before every exercise: how to place the phone, an animated stick figure doing
// the exercise correctly, and one animated figure per mistake the app checks. The
// mistakes are the form rules of the spec (UI-PRMD, Vakanski et al. 2018, Table 1;
// ml/rehab/spec.py DEFAULT_RULES), named with the same words as the cue the app gives.

import 'dart:math' as math;

import 'package:flutter/material.dart';
import 'package:ryo/features/rehab/exercise_info.dart';

typedef Pose = Map<String, Offset>;

/// A pose seen from the side (facing right): one arm and up to two legs. [kn2] etc.
/// are the far (back) leg; they default to the near leg.
Pose side({
  required Offset head,
  required Offset sh,
  required Offset el,
  required Offset wr,
  required Offset hip,
  required Offset kn,
  required Offset an,
  required Offset heel,
  required Offset toe,
  Offset? kn2,
  Offset? an2,
  Offset? heel2,
  Offset? toe2,
}) =>
    {
      'head': head, 'lsh': sh, 'rsh': sh, 'lel': el, 'rel': el, 'lwr': wr, 'rwr': wr,
      'lhip': hip, 'rhip': hip, 'lkn': kn, 'lan': an, 'lheel': heel, 'ltoe': toe,
      'rkn': kn2 ?? kn, 'ran': an2 ?? an, 'rheel': heel2 ?? heel, 'rtoe': toe2 ?? toe,
    };

/// Standing, seen from the front (the person's right on the left of the picture is
/// ignored: 'r' is drawn on the right). Arms hang by the sides.
const Pose frontStand = {
  'head': Offset(0.50, 0.15), 'lsh': Offset(0.42, 0.29), 'rsh': Offset(0.58, 0.29),
  'lel': Offset(0.40, 0.43), 'rel': Offset(0.60, 0.43), 'lwr': Offset(0.40, 0.55), 'rwr': Offset(0.60, 0.55),
  'lhip': Offset(0.45, 0.55), 'rhip': Offset(0.55, 0.55), 'lkn': Offset(0.45, 0.73), 'rkn': Offset(0.55, 0.73),
  'lan': Offset(0.45, 0.91), 'ran': Offset(0.55, 0.91), 'lheel': Offset(0.45, 0.93), 'rheel': Offset(0.55, 0.93),
  'ltoe': Offset(0.42, 0.935), 'rtoe': Offset(0.58, 0.935),
};

Pose _with(Pose base, Pose changes) => {...base, ...changes};

/// Moves the listed points of [p] by [d].
Pose _shift(Pose p, Offset d, Iterable<String> keys) => {
      ...p,
      for (final k in keys) k: p[k]! + d,
    };

const _upper = ['head', 'lsh', 'rsh', 'lel', 'rel', 'lwr', 'rwr'];

/// Tilts the upper body of [p] sideways by [deg] about the mid-hip (positive: towards
/// the right of the picture).
Pose _tilt(Pose p, double deg) {
  final c = (p['lhip']! + p['rhip']!) / 2;
  final a = deg * math.pi / 180;
  Offset rot(Offset q) {
    final d = q - c;
    return c + Offset(d.dx * math.cos(a) - d.dy * math.sin(a), d.dx * math.sin(a) + d.dy * math.cos(a));
  }

  return {...p, for (final k in _upper) k: rot(p[k]!)};
}

class Demo {
  const Demo(this.en, this.ms, this.keyframes, {this.chair = false});

  final String en, ms;

  /// Played forwards and back.
  final List<Pose> keyframes;
  final bool chair;

  String text(String lang) => lang == 'ms' ? ms : en;
}

class FormDemos {
  const FormDemos({required this.correct, required this.checklistEn, required this.checklistMs, required this.mistakes});

  final Demo correct;
  final List<String> checklistEn, checklistMs;
  final List<Demo> mistakes;

  List<String> checklist(String lang) => lang == 'ms' ? checklistMs : checklistEn;
}

// ------------------------------------------------------------------ deep squat (side)

final _sqStand = side(
  head: const Offset(0.50, 0.13), sh: const Offset(0.50, 0.25), el: const Offset(0.61, 0.26),
  wr: const Offset(0.73, 0.26), hip: const Offset(0.50, 0.52), kn: const Offset(0.51, 0.72),
  an: const Offset(0.50, 0.90), heel: const Offset(0.47, 0.93), toe: const Offset(0.59, 0.93),
);
final _sqDeep = side(
  head: const Offset(0.54, 0.39), sh: const Offset(0.50, 0.50), el: const Offset(0.62, 0.50),
  wr: const Offset(0.75, 0.49), hip: const Offset(0.38, 0.77), kn: const Offset(0.62, 0.73),
  an: const Offset(0.50, 0.90), heel: const Offset(0.47, 0.93), toe: const Offset(0.59, 0.93),
);
final _sqShallow = side(
  head: const Offset(0.51, 0.25), sh: const Offset(0.48, 0.37), el: const Offset(0.59, 0.37),
  wr: const Offset(0.71, 0.37), hip: const Offset(0.42, 0.63), kn: const Offset(0.60, 0.71),
  an: const Offset(0.50, 0.90), heel: const Offset(0.47, 0.93), toe: const Offset(0.59, 0.93),
);
final _sqBent = side(
  head: const Offset(0.73, 0.55), sh: const Offset(0.62, 0.60), el: const Offset(0.70, 0.70),
  wr: const Offset(0.78, 0.78), hip: const Offset(0.36, 0.76), kn: const Offset(0.62, 0.73),
  an: const Offset(0.50, 0.90), heel: const Offset(0.47, 0.93), toe: const Offset(0.59, 0.93),
);

// ---------------------------------------------------------------- inline lunge (side)

final _luStand = side(
  head: const Offset(0.48, 0.13), sh: const Offset(0.48, 0.25), el: const Offset(0.47, 0.40),
  wr: const Offset(0.48, 0.52), hip: const Offset(0.48, 0.52), kn: const Offset(0.56, 0.72),
  an: const Offset(0.63, 0.90), heel: const Offset(0.60, 0.93), toe: const Offset(0.70, 0.93),
  kn2: const Offset(0.41, 0.72), an2: const Offset(0.34, 0.89), heel2: const Offset(0.32, 0.88),
  toe2: const Offset(0.40, 0.93),
);
final _luDown = side(
  head: const Offset(0.48, 0.27), sh: const Offset(0.48, 0.39), el: const Offset(0.47, 0.53),
  wr: const Offset(0.48, 0.65), hip: const Offset(0.48, 0.66), kn: const Offset(0.64, 0.70),
  an: const Offset(0.63, 0.90), heel: const Offset(0.60, 0.93), toe: const Offset(0.70, 0.93),
  kn2: const Offset(0.43, 0.86), an2: const Offset(0.25, 0.90), heel2: const Offset(0.23, 0.87),
  toe2: const Offset(0.31, 0.93),
);
final _luLean = _with(_luDown, {
  'head': const Offset(0.70, 0.34), 'lsh': const Offset(0.62, 0.43), 'rsh': const Offset(0.62, 0.43),
  'lel': const Offset(0.65, 0.57), 'rel': const Offset(0.65, 0.57), 'lwr': const Offset(0.67, 0.68),
  'rwr': const Offset(0.67, 0.68),
});
// Seen from the front: the right leg steps forward (stays under the hip) and the left
// knee goes down behind it.
final _luFrontDown = _with(frontStand, {
  'head': const Offset(0.50, 0.27), 'lsh': const Offset(0.42, 0.41), 'rsh': const Offset(0.58, 0.41),
  'lel': const Offset(0.40, 0.55), 'rel': const Offset(0.60, 0.55), 'lwr': const Offset(0.40, 0.66),
  'rwr': const Offset(0.60, 0.66), 'lhip': const Offset(0.45, 0.67), 'rhip': const Offset(0.55, 0.67),
  'lkn': const Offset(0.45, 0.86), 'rkn': const Offset(0.56, 0.78),
});
final _luTilt = _tilt(_luFrontDown, 18);
final _luWide = _with(_luFrontDown, {
  'rkn': const Offset(0.66, 0.78), 'ran': const Offset(0.73, 0.91), 'rheel': const Offset(0.73, 0.93),
  'rtoe': const Offset(0.76, 0.935),
});

// ----------------------------------------------------------------- sit-to-stand (side)

final _ssSit = side(
  head: const Offset(0.44, 0.21), sh: const Offset(0.43, 0.33), el: const Offset(0.53, 0.41),
  wr: const Offset(0.45, 0.37), hip: const Offset(0.42, 0.60), kn: const Offset(0.62, 0.60),
  an: const Offset(0.62, 0.90), heel: const Offset(0.59, 0.93), toe: const Offset(0.69, 0.93),
);
final _ssMid = side(
  head: const Offset(0.63, 0.24), sh: const Offset(0.58, 0.34), el: const Offset(0.66, 0.43),
  wr: const Offset(0.58, 0.39), hip: const Offset(0.47, 0.58), kn: const Offset(0.64, 0.64),
  an: const Offset(0.62, 0.90), heel: const Offset(0.59, 0.93), toe: const Offset(0.69, 0.93),
);
final _ssUp = side(
  head: const Offset(0.59, 0.11), sh: const Offset(0.58, 0.23), el: const Offset(0.66, 0.32),
  wr: const Offset(0.59, 0.29), hip: const Offset(0.58, 0.50), kn: const Offset(0.62, 0.70),
  an: const Offset(0.62, 0.90), heel: const Offset(0.59, 0.93), toe: const Offset(0.69, 0.93),
);
Pose _arms(Pose p, Offset el, Offset wr) => _with(p, {'lel': el, 'rel': el, 'lwr': wr, 'rwr': wr});
final _ssLean = _arms(
  _with(_ssMid, {'head': const Offset(0.79, 0.40), 'lsh': const Offset(0.70, 0.45), 'rsh': const Offset(0.70, 0.45)}),
  const Offset(0.76, 0.53),
  const Offset(0.70, 0.48),
);
final _frontArmsCrossed = _with(frontStand, {
  'lel': const Offset(0.47, 0.42), 'rel': const Offset(0.53, 0.42), 'lwr': const Offset(0.56, 0.35),
  'rwr': const Offset(0.44, 0.35),
});
final _ssShift = _shift(
  _frontArmsCrossed,
  const Offset(0.08, 0.0),
  [..._upper, 'lhip', 'rhip'],
);

// ---------------------------------------------------------- shoulder abduction (front)

const _abFlat = {'rel': Offset(0.72, 0.29), 'rwr': Offset(0.85, 0.29)};
const _abUp = {'rel': Offset(0.62, 0.16), 'rwr': Offset(0.63, 0.04)};
final _abTop = _with(frontStand, _abUp);
final _abLean = _tilt(_abTop, -15);
final _abHead = _with(_abTop, {'head': const Offset(0.44, 0.17)});

FormDemos formDemos(String exercise) {
  switch (exercise) {
    case 'deep_squat':
      return FormDemos(
        correct: Demo('Correct', 'Betul', [_sqStand, _sqDeep]),
        checklistEn: const [
          'Hips go below your knees',
          'Heels stay on the floor',
          'Chest up: lean forward only a little',
        ],
        checklistMs: const [
          'Pinggul turun di bawah lutut',
          'Tumit kekal di lantai',
          'Dada tegak: condong ke hadapan sedikit sahaja',
        ],
        mistakes: [
          Demo('Too shallow: hips stay above the knees', 'Terlalu cetek: pinggul di atas lutut', [_sqStand, _sqShallow]),
          Demo('Bending forward too much', 'Terlalu membongkok', [_sqStand, _sqBent]),
        ],
      );
    case 'inline_lunge':
      return FormDemos(
        correct: Demo('Correct', 'Betul', [_luStand, _luDown]),
        checklistEn: const [
          'Body stays upright',
          'No leaning to the side',
          'Step straight forward, feet in line',
        ],
        checklistMs: const [
          'Badan kekal tegak',
          'Tidak condong ke sisi',
          'Langkah lurus ke hadapan, kaki sebaris',
        ],
        mistakes: [
          Demo('Leaning forward', 'Condong ke hadapan', [_luStand, _luLean]),
          Demo('Leaning to the side (front view)', 'Condong ke sisi (pandangan depan)', [frontStand, _luTilt]),
          Demo('Front foot steps out to the side (front view)', 'Kaki depan melangkah ke sisi (pandangan depan)',
              [frontStand, _luWide]),
        ],
      );
    case 'sit_to_stand':
      return FormDemos(
        correct: Demo('Correct', 'Betul', [_ssSit, _ssMid, _ssUp], chair: true),
        checklistEn: const [
          'Arms crossed on your chest the whole time',
          'Body fairly upright',
          'Weight on both legs',
        ],
        checklistMs: const [
          'Tangan disilangkan di dada sepanjang masa',
          'Badan agak tegak',
          'Berat pada kedua-dua kaki',
        ],
        mistakes: [
          Demo('Pushing off with the hands', 'Menolak dengan tangan', [
            _arms(_ssSit, const Offset(0.52, 0.47), const Offset(0.60, 0.58)),
            _arms(_ssMid, const Offset(0.62, 0.50), const Offset(0.66, 0.62)),
            _arms(_ssUp, const Offset(0.59, 0.37), const Offset(0.60, 0.49)),
          ], chair: true),
          Demo('Leaning too far forward', 'Terlalu condong ke hadapan', [_ssSit, _ssLean, _ssUp], chair: true),
          Demo('Weight shifted onto one leg (front view)', 'Berat pada satu kaki (pandangan depan)',
              [_frontArmsCrossed, _ssShift]),
        ],
      );
    case 'shoulder_abduction':
    default:
      return FormDemos(
        correct: Demo('Correct', 'Betul', [frontStand, _with(frontStand, _abFlat), _abTop]),
        checklistEn: const [
          'Raise the arm until it is beside your head',
          'Elbow straight',
          'Body upright, not leaning sideways',
          'Head straight',
        ],
        checklistMs: const [
          'Angkat lengan sehingga di sebelah kepala',
          'Siku lurus',
          'Badan tegak, tidak condong ke sisi',
          'Kepala lurus',
        ],
        mistakes: [
          Demo('Arm not raised high enough', 'Lengan tidak cukup tinggi',
              [frontStand, _with(frontStand, {'rel': const Offset(0.71, 0.24), 'rwr': const Offset(0.82, 0.18)})]),
          Demo('Elbow bent', 'Siku bengkok', [
            frontStand,
            _with(frontStand, {'rel': const Offset(0.72, 0.29), 'rwr': const Offset(0.74, 0.16)}),
            _with(frontStand, {'rel': const Offset(0.70, 0.17), 'rwr': const Offset(0.62, 0.10)}),
          ]),
          Demo('Body leaning sideways', 'Badan condong ke sisi', [frontStand, _abLean]),
          Demo('Head tilted', 'Kepala senget', [frontStand, _abHead]),
        ],
      );
  }
}

/// Stick figure at [pose] (unit square, y down).
class StickFigurePainter extends CustomPainter {
  StickFigurePainter(this.pose, this.color, {this.chair = false});

  final Pose pose;
  final Color color;
  final bool chair;

  static const _bones = [
    ('lsh', 'rsh'), ('lsh', 'lel'), ('lel', 'lwr'), ('rsh', 'rel'), ('rel', 'rwr'), ('lhip', 'rhip'),
    ('lhip', 'lkn'), ('lkn', 'lan'), ('lan', 'lheel'), ('lheel', 'ltoe'), ('lan', 'ltoe'),
    ('rhip', 'rkn'), ('rkn', 'ran'), ('ran', 'rheel'), ('rheel', 'rtoe'), ('ran', 'rtoe'),
  ];

  @override
  void paint(Canvas canvas, Size size) {
    final s = math.min(size.width, size.height);
    final o = Offset((size.width - s) / 2, (size.height - s) / 2);
    Offset p(Offset u) => o + Offset(u.dx * s, u.dy * s);
    final floor = Paint()
      ..color = Colors.grey.shade400
      ..strokeWidth = s * 0.01;
    canvas.drawLine(p(const Offset(0.08, 0.94)), p(const Offset(0.92, 0.94)), floor);
    if (chair) {
      final c = Paint()
        ..color = Colors.brown.shade300
        ..strokeWidth = s * 0.02
        ..strokeCap = StrokeCap.round;
      canvas.drawLine(p(const Offset(0.28, 0.635)), p(const Offset(0.48, 0.635)), c);
      canvas.drawLine(p(const Offset(0.28, 0.635)), p(const Offset(0.28, 0.32)), c);
      canvas.drawLine(p(const Offset(0.30, 0.635)), p(const Offset(0.30, 0.94)), c);
      canvas.drawLine(p(const Offset(0.46, 0.635)), p(const Offset(0.46, 0.94)), c);
    }
    final line = Paint()
      ..color = color
      ..strokeWidth = s * 0.028
      ..strokeCap = StrokeCap.round;
    for (final (a, b) in _bones) {
      final pa = pose[a], pb = pose[b];
      if (pa != null && pb != null && pa != pb) canvas.drawLine(p(pa), p(pb), line);
    }
    final ms = (pose['lsh']! + pose['rsh']!) / 2, mh = (pose['lhip']! + pose['rhip']!) / 2;
    canvas.drawLine(p(ms), p(mh), line);
    final head = pose['head']!;
    final r = s * 0.055;
    final toNeck = ms - head;
    final dist = toNeck.distance;
    if (dist > 0.06) canvas.drawLine(p(head + toNeck * (0.055 / dist)), p(ms), line);
    canvas.drawCircle(p(head), r, Paint()..color = color);
  }

  @override
  bool shouldRepaint(StickFigurePainter old) => old.pose != pose || old.color != color;
}

/// [demo] played forwards and back, pausing at each end.
class DemoFigure extends StatefulWidget {
  const DemoFigure({super.key, required this.demo, required this.color, this.size = 150});

  final Demo demo;
  final Color color;
  final double size;

  @override
  State<DemoFigure> createState() => _DemoFigureState();
}

class _DemoFigureState extends State<DemoFigure> with SingleTickerProviderStateMixin {
  late final AnimationController _c =
      AnimationController(vsync: this, duration: Duration(milliseconds: 1100 * widget.demo.keyframes.length))
        ..repeat(reverse: true);
  final _curve = const Interval(0.12, 0.88, curve: Curves.easeInOut);

  @override
  void dispose() {
    _c.dispose();
    super.dispose();
  }

  Pose _at(double t) {
    final k = widget.demo.keyframes;
    if (k.length == 1) return k.first;
    final x = _curve.transform(t) * (k.length - 1);
    final i = math.min(x.floor(), k.length - 2);
    final f = x - i;
    return {
      for (final key in k[i].keys) key: Offset.lerp(k[i][key], k[i + 1][key] ?? k[i][key], f)!,
    };
  }

  @override
  Widget build(BuildContext context) => SizedBox(
        width: widget.size,
        height: widget.size,
        child: AnimatedBuilder(
          animation: _c,
          builder: (_, __) => CustomPaint(
            painter: StickFigurePainter(_at(_c.value), widget.color, chair: widget.demo.chair),
          ),
        ),
      );
}

/// Before each exercise: placement, correct form and the mistakes the app checks.
/// Pops true when the person taps Start.
class FormDemoScreen extends StatelessWidget {
  const FormDemoScreen({super.key, required this.info, required this.lang});

  final ExerciseInfo info;
  final String lang;

  @override
  Widget build(BuildContext context) {
    final d = formDemos(info.id);
    final t = Theme.of(context).textTheme;
    final ms = lang == 'ms';
    final good = Colors.green.shade600, bad = Colors.red.shade600;
    return Scaffold(
      appBar: AppBar(title: Text(info.name(lang))),
      body: ListView(
        padding: const EdgeInsets.fromLTRB(16, 8, 16, 24),
        children: [
          Card(
            child: ListTile(
              leading: const Icon(Icons.phone_iphone),
              title: Text(ms ? 'Kedudukan telefon' : 'Phone placement'),
              subtitle: Text(info.placement(lang)),
            ),
          ),
          const SizedBox(height: 12),
          Row(children: [
            Icon(Icons.check_circle, color: good),
            const SizedBox(width: 8),
            Expanded(child: Text(ms ? 'Postur yang betul' : 'Correct posture', style: t.titleLarge)),
          ]),
          const SizedBox(height: 8),
          Card(
            child: Padding(
              padding: const EdgeInsets.all(12),
              child: Row(
                crossAxisAlignment: CrossAxisAlignment.center,
                children: [
                  DemoFigure(demo: d.correct, color: good, size: 160),
                  const SizedBox(width: 12),
                  Expanded(
                    child: Column(
                      crossAxisAlignment: CrossAxisAlignment.start,
                      children: [
                        for (final c in d.checklist(lang))
                          Padding(
                            padding: const EdgeInsets.symmetric(vertical: 3),
                            child: Row(crossAxisAlignment: CrossAxisAlignment.start, children: [
                              Icon(Icons.check, size: 18, color: good),
                              const SizedBox(width: 6),
                              Expanded(child: Text(c, style: t.bodyMedium)),
                            ]),
                          ),
                      ],
                    ),
                  ),
                ],
              ),
            ),
          ),
          const SizedBox(height: 16),
          Row(children: [
            Icon(Icons.cancel, color: bad),
            const SizedBox(width: 8),
            Expanded(child: Text(ms ? 'Postur yang salah' : 'Wrong posture', style: t.titleLarge)),
          ]),
          const SizedBox(height: 4),
          Text(
            ms
                ? 'Aplikasi akan menandakan ulangan sebagai salah jika berlaku:'
                : 'The app marks a rep as wrong when it sees:',
            style: t.bodyMedium,
          ),
          const SizedBox(height: 8),
          GridView.count(
            crossAxisCount: 2,
            shrinkWrap: true,
            physics: const NeverScrollableScrollPhysics(),
            mainAxisSpacing: 8,
            crossAxisSpacing: 8,
            childAspectRatio: 0.78,
            children: [
              for (final m in d.mistakes)
                Card(
                  child: Padding(
                    padding: const EdgeInsets.all(8),
                    child: Column(
                      children: [
                        Expanded(child: FittedBox(child: DemoFigure(demo: m, color: bad))),
                        const SizedBox(height: 4),
                        Text(m.text(lang), textAlign: TextAlign.center, style: t.bodySmall),
                      ],
                    ),
                  ),
                ),
            ],
          ),
          const SizedBox(height: 12),
          Text(
            ms
                ? 'Piawaian: set data UI-PRMD (Vakanski et al. 2018).'
                : 'Standard: the UI-PRMD dataset (Vakanski et al. 2018).',
            style: t.bodySmall?.copyWith(color: Colors.grey),
          ),
        ],
      ),
      bottomNavigationBar: SafeArea(
        child: Padding(
          padding: const EdgeInsets.fromLTRB(16, 8, 16, 12),
          child: Row(children: [
            Expanded(
              child: OutlinedButton(
                style: OutlinedButton.styleFrom(minimumSize: const Size.fromHeight(52)),
                onPressed: () => Navigator.pop(context, false),
                child: Text(ms ? 'Batal' : 'Cancel'),
              ),
            ),
            const SizedBox(width: 12),
            Expanded(
              flex: 2,
              child: FilledButton.icon(
                style: FilledButton.styleFrom(minimumSize: const Size.fromHeight(52)),
                onPressed: () => Navigator.pop(context, true),
                icon: const Icon(Icons.play_arrow),
                label: Text(ms ? 'Saya faham, mula' : 'Got it, start'),
              ),
            ),
          ]),
        ),
      ),
    );
  }
}
