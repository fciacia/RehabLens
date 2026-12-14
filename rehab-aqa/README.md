# Rehab AQA

On-device rehabilitation exercise quality assessment for a final year project (Universiti Malaya).
The phone camera tracks the body with ML Kit pose detection (BlazePose), each repetition is reduced to
12 joints and 9 joint angles, and a small model (< 80,000 parameters or tree nodes) says whether the
repetition was done correctly, with a cue on what to fix. Nothing leaves the phone unless the user
exports or shares it.

Exercises: deep squat, inline lunge, sit-to-stand, standing shoulder abduction.
Data: UI-PRMD (Kinect) and REHAB24-6 (public video). No data is collected from people.

## Status

Started from an earlier fitness-coach app. Cloud features (LLM coaching, Firebase, RAG, video upload)
have been removed. The app counts repetitions, judges each one on the phone, gives a cue in English or
Malay, keeps the history in SQLite and can make a PDF report for a therapist.

| Exercise | Judged by | Accuracy on two held-out people (Python twin of the app) |
|---|---|---|
| Deep squat | form rules (depth, trunk) | 50.0% |
| Inline lunge | TCN, int8 TFLite | 85.4% |
| Shoulder abduction | trees, JSON | 95.1% |
| Sit-to-stand | trees, JSON | no camera data to test on |

Squat uses rules because its camera data labels deep squats as incorrect, the opposite of what the app
teaches. That is also why its score is low here; on the author's 61 recorded squats, which were used to
set the rules, it is 90.2%. This is a student project, not a medical device.

- [docs/REPORT_DRAFT.md](docs/REPORT_DRAFT.md): methods and results
- [docs/PROPOSAL_VALIDATION.md](docs/PROPOSAL_VALIDATION.md): the proposal checked against the code, and what is left
- [docs/EDIT_PLAN.md](docs/EDIT_PLAN.md): the original build plan

## Run

```bash
flutter pub get
flutter analyze
flutter test
flutter run --release   # real iPhone; camera does not work in the simulator
```

`ml/` holds the Python training and evaluation code. Its scripts are numbered in the order they run; the
appendix of the report draft lists the commands.
