// report_pdf.dart
// One session as a PDF for the physiotherapist (proposal Fig. 1 and 7c): the summary,
// each repetition's verdict and cue, and the range-of-motion trend over sessions. Built
// on the phone from LocalStore; it leaves the phone only if the user shares it.
// The PDF's built-in font covers Latin-1 only, so texts here avoid other characters.

import 'dart:typed_data';

import 'package:pdf/pdf.dart';
import 'package:pdf/widgets.dart' as pw;
import 'package:ryo/data/local_store.dart';
import 'package:ryo/features/rehab/exercise_info.dart';
import 'package:ryo/features/rehab/progress_screen.dart';

/// Sessions shown in the trend table (the most recent ones).
const _trendRows = 10;

String _date(int ms) {
  final d = DateTime.fromMillisecondsSinceEpoch(ms);
  String two(int v) => v.toString().padLeft(2, '0');
  return '${d.year}-${two(d.month)}-${two(d.day)} ${two(d.hour)}:${two(d.minute)}';
}

/// [trend]: this exercise's sessions up to and including [session], oldest first.
Future<Uint8List> buildSessionReport({
  required SessionRow session,
  required List<RepRow> reps,
  required List<SessionPoint> trend,
  required String lang,
}) {
  final ms = lang == 'ms';
  final info = exerciseInfo(session.exercise);
  final scored = reps.where((r) => !r.rejected).toList();
  final correct = scored.where((r) => !(r.incorrect ?? false)).length;
  final recent = trend.length > _trendRows ? trend.sublist(trend.length - _trendRows) : trend;
  String deg(double? v) => v == null ? '-' : '${v.toStringAsFixed(0)}°';

  String verdict(RepRow r) {
    if (r.rejected) return ms ? 'Tidak jelas' : 'Not visible';
    final v = (r.incorrect ?? false) ? (ms ? 'Perlu dibaiki' : 'Needs work') : (ms ? 'Betul' : 'Correct');
    return r.flaggedWrong ? '$v *' : v;
  }

  pw.Widget table(List<String> head, List<List<String>> rows) => pw.TableHelper.fromTextArray(
        headers: head,
        data: rows,
        headerStyle: pw.TextStyle(fontWeight: pw.FontWeight.bold, fontSize: 10),
        cellStyle: const pw.TextStyle(fontSize: 10),
        headerDecoration: const pw.BoxDecoration(color: PdfColors.grey200),
        cellAlignment: pw.Alignment.centerLeft,
        border: pw.TableBorder.all(color: PdfColors.grey400, width: 0.5),
      );
  pw.Widget heading(String t) => pw.Padding(
        padding: const pw.EdgeInsets.only(top: 18, bottom: 6),
        child: pw.Text(t, style: pw.TextStyle(fontSize: 13, fontWeight: pw.FontWeight.bold)),
      );

  final doc = pw.Document(title: 'RehabLens - ${info.name(lang)}');
  doc.addPage(pw.MultiPage(
    pageFormat: PdfPageFormat.a4,
    margin: const pw.EdgeInsets.all(40),
    footer: (c) => pw.Text(
      ms
          ? 'Prototaip penyelidikan. Ia menyokong ahli fisioterapi dan bukan peranti perubatan; keputusan boleh silap.'
          : 'Research prototype. It supports a physiotherapist and is not a medical device; verdicts can be wrong.',
      style: const pw.TextStyle(fontSize: 8, color: PdfColors.grey700),
    ),
    build: (_) => [
      pw.Text(ms ? 'Laporan sesi RehabLens' : 'RehabLens session report',
          style: pw.TextStyle(fontSize: 18, fontWeight: pw.FontWeight.bold)),
      pw.SizedBox(height: 6),
      pw.Text('${info.name(lang)}  |  ${_date(session.startedMs)}'),
      pw.SizedBox(height: 4),
      pw.Text(ms
          ? 'Betul: $correct daripada ${scored.length} ulangan yang dinilai'
              '${reps.length > scored.length ? ' (${reps.length - scored.length} tidak jelas)' : ''}'
          : 'Correct: $correct of ${scored.length} judged repetitions'
              '${reps.length > scored.length ? ' (${reps.length - scored.length} not visible)' : ''}'),
      heading(ms ? 'Ulangan' : 'Repetitions'),
      table(
        [ms ? 'No.' : 'Rep', ms ? 'Keputusan' : 'Verdict', info.romLabel(lang), ms ? 'Petunjuk' : 'Cue'],
        [
          for (final r in reps) ['${r.index}', verdict(r), deg(r.rom), r.cue(lang) ?? ''],
        ],
      ),
      if (reps.any((r) => r.flaggedWrong))
        pw.Padding(
          padding: const pw.EdgeInsets.only(top: 4),
          child: pw.Text(ms ? '* Pengguna menandakan keputusan ini salah.' : '* The user marked this verdict as wrong.',
              style: const pw.TextStyle(fontSize: 9)),
        ),
      if (recent.isNotEmpty) ...[
        heading(ms ? 'Kemajuan (sesi terkini)' : 'Progress (most recent sessions)'),
        table(
          [
            ms ? 'Sesi' : 'Session',
            '${info.romLabel(lang)} (${ms ? 'purata' : 'mean'})',
            ms ? 'Ulangan betul' : 'Correct repetitions',
          ],
          [
            for (final p in recent)
              [
                _date(p.session.startedMs),
                deg(p.rom),
                p.correctRate == null ? '-' : '${(p.correctRate! * 100).toStringAsFixed(0)}%',
              ],
          ],
        ),
        pw.Padding(
          padding: const pw.EdgeInsets.only(top: 4),
          child: pw.Text(
              info.romHigherIsBetter
                  ? (ms ? 'Sudut lebih tinggi = lebih banyak pergerakan.' : 'A higher angle means more movement.')
                  : (ms ? 'Sudut lebih rendah = lebih dalam.' : 'A lower angle means a deeper movement.'),
              style: const pw.TextStyle(fontSize: 9)),
        ),
      ],
    ],
  ));
  return doc.save();
}
