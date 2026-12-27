# Sample data

100 X-rays from [FracAtlas](https://doi.org/10.6084/m9.figshare.22363012), with bounding boxes in YOLO format. This is enough to run the whole YOLOv8 pipeline, but far too little to train a useful model.

| Split | With a fracture | Without | Total |
| --- | --- | --- | --- |
| train | 30 | 30 | 60 |
| val | 10 | 10 | 20 |
| test | 10 | 10 | 20 |

## Source and licence

FracAtlas is licensed by its authors under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), and so is this sample. If you reuse it, credit them:

> Abedeen, I., Rahman, M. A., Zohra Prottyasha, F., Ahmed, T., Mohmud Chowdhury, T., & Shatabda, S. (2023). FracAtlas: A Dataset for Fracture Classification, Localization and Segmentation of Musculoskeletal Radiographs. figshare. Dataset. https://doi.org/10.6084/m9.figshare.22363012.v7

The authors also ask users to acknowledge [the dataset paper](https://doi.org/10.1038/s41597-023-02432-4) in *Scientific Data*.

**Changes made:** 100 of the 4,083 images were selected and regrouped into train, val and test folders, and the class `fractured` was renamed `fracture`. The image and label files themselves are unmodified. `scripts/build_sample_dataset.py` recreates the selection.

## Limitations

- Half of these images show a fracture, compared with about 18% of FracAtlas.
- FracAtlas has no patient IDs, so images of one patient could appear in more than one split.
- The authors note that labelling errors are possible.
