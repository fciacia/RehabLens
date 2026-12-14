// rehab_settings.dart
// App preferences for the rehab screens, kept on the phone (SharedPreferences),
// plus the shared providers: the preprocessing spec and the local store.

import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:ryo/core/aqa/preprocess_spec.dart';
import 'package:ryo/data/local_store.dart';
import 'package:ryo/domain/services/settings_service.dart' show sharedPreferencesProvider;
import 'package:shared_preferences/shared_preferences.dart';

class RehabSettings {
  const RehabSettings({this.language = 'en', this.voiceCues = true, this.useInt8 = true, this.developer = false, this.frameLog = false});

  /// 'en' | 'ms' (cue text and spoken cues).
  final String language;
  final bool voiceCues;

  /// int8 model (default) or the float32 one (E3a comparison).
  final bool useInt8;

  /// Shows timings and P(incorrect) on the live screen.
  final bool developer;

  /// Writes every session's raw landmarks (no video) to the app's Documents folder
  /// (aqa_log.dart). Off unless a developer turns it on.
  final bool frameLog;

  RehabSettings copyWith({String? language, bool? voiceCues, bool? useInt8, bool? developer, bool? frameLog}) =>
      RehabSettings(
        language: language ?? this.language,
        voiceCues: voiceCues ?? this.voiceCues,
        useInt8: useInt8 ?? this.useInt8,
        developer: developer ?? this.developer,
        frameLog: frameLog ?? this.frameLog,
      );
}

class RehabSettingsNotifier extends StateNotifier<RehabSettings> {
  RehabSettingsNotifier(this._prefs)
      : super(RehabSettings(
          language: _prefs.getString(_kLang) ?? 'en',
          voiceCues: _prefs.getBool(_kVoice) ?? true,
          useInt8: _prefs.getBool(_kInt8) ?? true,
          developer: _prefs.getBool(_kDev) ?? false,
          frameLog: _prefs.getBool(_kLog) ?? false,
        ));

  static const _kLang = 'rehab_language', _kVoice = 'rehab_voice_cues', _kInt8 = 'rehab_int8', _kDev = 'rehab_dev', _kLog = 'rehab_frame_log';
  final SharedPreferences _prefs;

  Future<void> setLanguage(String v) async {
    await _prefs.setString(_kLang, v);
    state = state.copyWith(language: v);
  }

  Future<void> setVoiceCues(bool v) async {
    await _prefs.setBool(_kVoice, v);
    state = state.copyWith(voiceCues: v);
  }

  Future<void> setUseInt8(bool v) async {
    await _prefs.setBool(_kInt8, v);
    state = state.copyWith(useInt8: v);
  }

  Future<void> setFrameLog(bool v) async {
    await _prefs.setBool(_kLog, v);
    state = state.copyWith(frameLog: v);
  }

  Future<void> setDeveloper(bool v) async {
    await _prefs.setBool(_kDev, v);
    state = state.copyWith(developer: v);
  }
}

final rehabSettingsProvider = StateNotifierProvider<RehabSettingsNotifier, RehabSettings>(
  (ref) => RehabSettingsNotifier(ref.watch(sharedPreferencesProvider)),
);

final specProvider = FutureProvider<PreprocessSpec>((ref) => PreprocessSpec.loadAsset());

final localStoreProvider = FutureProvider<LocalStore>((ref) async {
  final store = await LocalStore.open();
  ref.onDispose(store.close);
  return store;
});

/// Bumped after a session is saved or edited, so lists and charts reload.
final storeVersionProvider = StateProvider<int>((ref) => 0);
