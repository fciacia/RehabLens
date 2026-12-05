import 'dart:io';
import 'dart:ui' as ui;

import 'package:flutter/material.dart';
import 'package:flutter/rendering.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:ryo/features/rehab/exercise_info.dart';
import 'package:ryo/features/rehab/form_demo.dart';

void main() {
  for (final e in exercises) {
    for (final lang in ['en', 'ms']) {
      testWidgets('form demo for ${e.id} ($lang) shows the correct form and every mistake', (tester) async {
        tester.view.physicalSize = const Size(1179, 6000); // tall enough to build the whole list
        tester.view.devicePixelRatio = 3;
        addTearDown(tester.view.reset);
        await tester.pumpWidget(MaterialApp(home: FormDemoScreen(info: e, lang: lang)));
        for (var i = 0; i < 6; i++) {
          await tester.pump(const Duration(milliseconds: 400));
        }
        final d = formDemos(e.id);
        expect(find.byType(DemoFigure), findsNWidgets(1 + d.mistakes.length));
        for (final m in d.mistakes) {
          expect(find.text(m.text(lang)), findsOneWidget);
        }
        expect(tester.takeException(), isNull);
      });
    }
  }

  test('every demo keyframe has the same points', () {
    for (final e in exercises) {
      final d = formDemos(e.id);
      for (final demo in [d.correct, ...d.mistakes]) {
        final keys = demo.keyframes.first.keys.toSet();
        for (final k in demo.keyframes) {
          expect(k.keys.toSet(), keys, reason: '${e.id}: ${demo.en}');
        }
      }
    }
  });

  // Writes the figures to PNG for a visual check:
  //   FORM_DEMO_PNG=<dir> flutter test test/features/form_demo_test.dart
  final out = Platform.environment['FORM_DEMO_PNG'];
  testWidgets('render demo figures to PNG', (tester) async {
    tester.view.physicalSize = const Size(1000, 1200);
    tester.view.devicePixelRatio = 1;
    addTearDown(tester.view.reset);
    for (final e in exercises) {
      final d = formDemos(e.id);
      final demos = [d.correct, ...d.mistakes];
      final key = GlobalKey();
      await tester.pumpWidget(Directionality(
        textDirection: TextDirection.ltr,
        child: RepaintBoundary(
          key: key,
          child: Container(
            color: Colors.white,
            child: Column(mainAxisSize: MainAxisSize.min, children: [
              for (var i = 0; i < demos.length; i++)
                Row(mainAxisSize: MainAxisSize.min, children: [
                  for (final k in demos[i].keyframes)
                    Container(
                      width: 160,
                      height: 160,
                      margin: const EdgeInsets.all(2),
                      color: Colors.grey.shade100,
                      child: CustomPaint(
                        painter: StickFigurePainter(k, i == 0 ? Colors.green : Colors.red, chair: demos[i].chair),
                      ),
                    ),
                ]),
            ]),
          ),
        ),
      ));
      await tester.runAsync(() async {
        final b = key.currentContext!.findRenderObject()! as RenderRepaintBoundary;
        final img = await b.toImage();
        final png = await img.toByteData(format: ui.ImageByteFormat.png);
        File('$out/${e.id}.png').writeAsBytesSync(png!.buffer.asUint8List());
      });
    }
  }, skip: out == null);
}
