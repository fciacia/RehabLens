// app.dart
// RehabLens app shell: Home (exercises + recent sessions), Progress (ROM
// dashboard), Settings. The live exercise and results screens are pushed routes.

import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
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
