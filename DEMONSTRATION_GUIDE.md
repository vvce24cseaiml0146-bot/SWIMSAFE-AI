# SWIMSAFE AI Teacher Demonstration

## Before the demonstration

1. Check **Project status** in `README.md` and the current training log. Training and evaluation status can change while a run is active.
2. Confirm the selected custom checkpoint exists. The smoke-test checkpoint may be enabled in the sidebar for a limited functionality demo, but it is not the final trained model and must be described as a smoke test.
3. If no compatible checkpoint is available, demonstrate the dashboard's truthful unavailable-model and empty-data states instead of claiming inference succeeded.
4. Start the dashboard from the project directory:

   ```powershell
   .\.venv\Scripts\python.exe -m streamlit run app.py
   ```

5. Open <http://localhost:8501>. Do not stop or restart an active training process.

## Suggested 5–7 minute walkthrough

1. **Objective:** introduce AI-assisted aquatic monitoring and emphasize human supervision.
2. **Overview:** explain actual SQLite totals, model availability, and training status.
3. **Image Detection:** upload an authorized swimming-related image, run the selected model, compare original/annotated output, explain classes and confidence, and download the result.
4. **Video Analysis:** if a compatible checkpoint and suitable short video are available, show frame-skipped processing and the annotated MP4. Explain that possible alerts are based on detections across consecutive processed frames.
5. **History and Analytics:** show records and charts only if the demonstration has generated real database entries; otherwise explain the empty states.
6. **Model Performance:** report metrics only if a real held-out test evaluation report exists. Distinguish smoke-test weights from a completed full training run.
7. **Limitations:** mention false positives/negatives, CPU speed, camera constraints, and the requirement for human verification.

## What live monitoring currently does

The Live Monitoring page can check whether the configured camera opens or capture and analyse one frame when the user requests it. It does **not** implement a continuously running camera feed or a start/stop streaming session. If the camera is unavailable, state that clearly and continue with image/video demonstrations.

## Short presentation script

> “SWIMSAFE AI is an experimental computer-vision prototype for aquatic-safety monitoring. It uses YOLOv8 to locate and classify Swimming, Person out of water, and Drowning. I’ll run the selected local model on this image and explain the predicted boxes and confidence scores. These are predictions, not proof of an emergency. Video analysis can record detections and raise a possible-drowning alert when a prediction persists across processed frames. The dashboard stores detection metadata for history and analytics. Our current training and test-evaluation status is shown here; we do not claim unmeasured accuracy. This prototype can make mistakes and cannot replace trained lifeguards, direct supervision, or emergency services.”

## Safety statement

SWIMSAFE AI is not a certified drowning-detection or emergency-response system. It cannot guarantee emergency detection and must not replace trained lifeguards, direct supervision, or emergency services. Every possible alert must be checked by a person immediately.
