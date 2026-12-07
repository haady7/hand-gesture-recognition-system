"""Webcam gesture recognition reconstructed from the academic report."""
import argparse
from pathlib import Path


def main():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, default=root / 'models' / 'mp_hand_gesture')
    parser.add_argument('--labels', type=Path, default=root / 'models' / 'gesture.names')
    parser.add_argument('--camera', type=int, default=0)
    args = parser.parse_args()
    if not args.model.exists() or not args.labels.is_file():
        parser.error('Missing original model or labels. Place mp_hand_gesture and gesture.names in models/ or specify --model and --labels.')
    import cv2
    import mediapipe as mp
    import numpy as np
    from tensorflow.keras.models import load_model

    labels = args.labels.read_text(encoding='utf-8').splitlines()
    if not labels or any(not label.strip() for label in labels):
        parser.error('The label file must contain one non-empty class name per line.')
    model = load_model(str(args.model), compile=False)
    camera = cv2.VideoCapture(args.camera)
    try:
        if not camera.isOpened():
            raise RuntimeError('Unable to open webcam. Check permissions or --camera.')
        mp_hands = mp.solutions.hands
        with mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7) as hands:
            while True:
                ok, frame = camera.read()
                if not ok:
                    raise RuntimeError('Unable to read webcam frame.')
                height, width = frame.shape[:2]
                frame = cv2.flip(frame, 1)
                result = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                label = ''
                if result.multi_hand_landmarks:
                    hand = result.multi_hand_landmarks[0]
                    # Preserve the screenshot's height-for-x, width-for-y convention
                    # for compatibility with the original pretrained model.
                    landmarks = [[int(p.x * height), int(p.y * width)] for p in hand.landmark]
                    prediction = np.asarray(model.predict(np.asarray([landmarks], dtype=np.float32), verbose=0))
                    if prediction.shape != (1, len(labels)):
                        raise ValueError('Model output does not match the supplied class labels.')
                    label = labels[int(np.argmax(prediction[0]))]
                    mp.solutions.drawing_utils.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)
                cv2.putText(frame, label, (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2, cv2.LINE_AA)
                cv2.imshow('Output', frame)
                if cv2.waitKey(1) & 0xFF in (ord('q'), 27):
                    break
    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
