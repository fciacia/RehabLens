// The app theme builds in debug mode, and the progress charts label round values only.

import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:ryo/app.dart';
import 'package:ryo/data/local_store.dart';
import 'package:ryo/domain/services/settings_service.dart' show sharedPreferencesProvider;
import 'package:ryo/features/rehab/home_screen.dart';
import 'package:ryo/features/rehab/progress_screen.dart';
import 'package:shared_preferences/shared_preferences.dart';

Future<void> _openProgress(WidgetTester t, List<double> roms) async {
  SharedPreferences.setMockInitialValues({});
  final prefs = await SharedPreferences.getInstance();
  await t.pumpWidget(ProviderScope(
    overrides: [
      sharedPreferencesProvider.overrideWithValue(prefs),
      recentSessionsProvider.overrideWith((ref) async => const []),
      progressProvider.overrideWith((ref, ex) async => [
            for (var i = 0; i < roms.length; i++)
              SessionPoint(SessionRow(id: i, exercise: ex, startedMs: i, nReps: 10), roms[i], 0.5),
          ]),
    ],
    child: const RyoApp(),
  ));
  await t.pumpAndSettle();
  expect(find.text('Choose an exercise'), findsOneWidget);
  await t.tap(find.text('Progress'));
  await t.pumpAndSettle();
}

void main() {
  test('niceAxis contains the data and ends on whole steps', () {
    for (final (lo, hi) in [(131.9, 158.4), (90.0, 90.0), (62.5, 63.1), (0.0, 100.0), (40.0, 175.0)]) {
      final a = niceAxis(lo, hi);
      expect(a.min <= lo && a.max >= hi && a.max > a.min, isTrue);
      expect(a.min % a.step, 0);
      expect(a.max % a.step, 0);
    }
  });

  testWidgets('app builds and the chart labels do not overlap', (t) async {
    await _openProgress(t, [131.9, 138.8, 144.6, 132.6, 143.0, 158.4]);
    expect(find.text('130'), findsOneWidget);
    expect(find.text('160'), findsOneWidget);
    expect(find.textContaining('158.4'), findsNothing);
    expect(find.textContaining('131.9'), findsNothing);
  });

  testWidgets('a long history labels only some sessions', (t) async {
    await _openProgress(t, [for (var i = 0; i < 60; i++) 130.0 + i % 20]);
    expect(find.text('57'), findsNothing);
    expect(find.text('56'), findsWidgets);
  });

  testWidgets('one session still draws', (t) async {
    await _openProgress(t, [90]);
    expect(find.text('90'), findsWidgets);
  });
}
