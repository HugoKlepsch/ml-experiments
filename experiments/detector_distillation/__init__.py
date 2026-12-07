"""Object detection by distillation: a large detector labels images, a small one learns from them.

    detector_distillation.voc       Pascal VOC classes, splits and annotations
    detector_distillation.metrics   mean average precision with the VOC matching rules
    detector_distillation.teacher   run the teacher over VOC, cache its detections, score it
    detector_distillation.train     train an SSDLite student on real or teacher labels
    detector_distillation.report    tabulate saved runs, each config over its seeds
    detector_distillation.rescore   re-score saved runs against the current answer keys
    detector_distillation.export    export a student to ONNX for the browser demo

The data lives under data/ and runs land in runs/<name>/, both in this
directory and gitignored. See README.md here for the experiment and its results.
"""
