import 'dart:io';

import 'package:flutter_test/flutter_test.dart';
import 'package:ryo/data/local_store.dart';
import 'package:ryo/features/rehab/progress_screen.dart';
import 'package:ryo/features/rehab/report_pdf.dart';

RepRow _rep(int i, {bool rejected = false, bool incorrect = false, bool flagged = false}) => RepRow(
      sessionId: 1,
      index: i,
      startMs: i * 4000,
      endMs: i * 4000 + 3000,
      rejected: rejected,
      incorrect: rejected ? null : incorrect,
      cueEn: incorrect ? 'Keep your chest up' : null,
      cueMs: incorrect ? 'Tegakkan dada anda' : null,
      rom: rejected ? null : 80.0 + i,
      flaggedWrong: flagged,
    );

void main() {
  for (final lang in ['en', 'ms']) {
    test('therapist report builds a PDF ($lang), also for many reps and a rejected one', () async {
      final session = SessionRow(
          id: 1, exercise: 'deep_squat', startedMs: DateTime(2026, 12, 14, 10).millisecondsSinceEpoch, nReps: 60);
      final reps = [
        for (var i = 1; i <= 60; i++) _rep(i, rejected: i == 4, incorrect: i % 3 == 0, flagged: i == 6),
      ];
      final bytes = await buildSessionReport(
        session: session,
        reps: reps,
        trend: [SessionPoint(session, 82, 0.66), SessionPoint(session, null, null)],
        lang: lang,
      );
      expect(String.fromCharCodes(bytes.take(5)), '%PDF-');
      final dir = Platform.environment['REHAB_REPORT_OUT'];
      if (dir != null) File('$dir/report_$lang.pdf').writeAsBytesSync(bytes);
    });
  }
}
