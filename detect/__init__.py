"""Object detection by distillation: a large detector labels images, a small one learns from them.

    detect.voc       Pascal VOC classes, splits and annotations
    detect.metrics   mean average precision with the VOC matching rules
    detect.teacher   run the teacher over VOC, cache its detections, score it
    detect.train     train an SSDLite student on real or teacher labels
    detect.report    tabulate saved runs, each config over its seeds
    detect.rescore   re-score saved runs against the current answer keys

The data lives under data/ (gitignored); runs land in runs/detect/<name>/.
See detect/README.md for the experiment and its results.
"""
