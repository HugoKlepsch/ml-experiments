"""Object detection by distillation: a large detector labels images, a small one learns from them.

Pascal VOC, where real labels exist to judge by:

    detector_distillation.voc           Pascal VOC classes, splits and annotations
    detector_distillation.metrics       mean average precision with the VOC matching rules
    detector_distillation.teacher       run the teacher over VOC, cache its detections, score it
    detector_distillation.train         train an SSDLite student on real or teacher labels
    detector_distillation.report        tabulate saved runs, each config over its seeds
    detector_distillation.rescore       re-score saved runs against the current answer keys
    detector_distillation.export        export a student to ONNX for the browser demo

YouTube video, where no labels exist but the teacher's:

    detector_distillation.video         download videos, keep a frame a second, split each by time
    detector_distillation.video_label   label every frame with the teacher, write the YOLO dataset
    detector_distillation.video_train   train a YOLO26s student, from random weights or from COCO
    detector_distillation.handcheck     pick test frames to check by hand, load the checked labels
    detector_distillation.video_score   score students and teacher variants on the held-out frames

The data lives under data/ and runs land in runs/<name>/, both in this
directory and gitignored. See README.md here for the experiment and its results.
"""
