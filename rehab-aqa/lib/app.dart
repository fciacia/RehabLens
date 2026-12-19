// app.dart
// RehabLens app shell: Home (exercises + recent sessions), Progress (ROM
// dashboard), Settings. The live exercise and results screens are pushed routes.

import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:ryo/core/dev/autorun.dart';
import 'package:ryo/features/rehab/home_screen.dart';
import 'package:ryo/features/rehab/progress_screen.dart';
import 'package:ryo/features/rehab/settings_screen.dart';

class RyoApp extends ConsumerWidget {
  const RyoApp({super.key});

  @override
  Widget build(BuildContext context, WidgetRef ref) => MaterialApp(
        title: 'RehabLens',
        debugShowCheckedModeBanner: false,
        theme: ThemeData(
          colorScheme: ColorScheme.fromSeed(seedColor: const Color(0xFF00897B)),
          useMaterial3: true,
          textTheme: Typography.material2021().black.apply(fontSizeFactor: 1.1),
        ),
        home: const _RootShell(),
        builder: (context, child) => _AutorunBanner(child: child ?? const SizedBox.shrink()),
      );
}

/// Shows what a developer run (lib/core/dev/autorun.dart) is doing; invisible otherwise.
class _AutorunBanner extends StatelessWidget {
  const _AutorunBanner({required this.child});

  final Widget child;

  @override
  Widget build(BuildContext context) => ValueListenableBuilder<String?>(
        valueListenable: autorunStatus,
        builder: (context, text, _) => Stack(children: [
          child,
          if (text != null)
            Positioned(
              left: 12,
              right: 12,
              top: MediaQuery.of(context).padding.top + 12,
              child: Material(
                elevation: 6,
                borderRadius: BorderRadius.circular(12),
                color: const Color(0xFF00695C),
                child: Padding(
                  padding: const EdgeInsets.all(14),
                  child: Text(text, style: const TextStyle(color: Colors.white, fontSize: 16)),
                ),
              ),
            ),
        ]),
      );
}

class _RootShell extends StatefulWidget {
  const _RootShell();

  @override
  State<_RootShell> createState() => _RootShellState();
}

class _RootShellState extends State<_RootShell> {
  int _index = 0;

  static const _screens = [RehabHomeScreen(), ProgressScreen(), RehabSettingsScreen()];

  @override
  Widget build(BuildContext context) => Scaffold(
        body: IndexedStack(index: _index, children: _screens),
        bottomNavigationBar: NavigationBar(
          selectedIndex: _index,
          onDestinationSelected: (i) => setState(() => _index = i),
          destinations: const [
            NavigationDestination(icon: Icon(Icons.home_outlined), selectedIcon: Icon(Icons.home), label: 'Home'),
            NavigationDestination(icon: Icon(Icons.show_chart), label: 'Progress'),
            NavigationDestination(icon: Icon(Icons.settings_outlined), selectedIcon: Icon(Icons.settings), label: 'Settings'),
          ],
        ),
      );
}
