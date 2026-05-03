import pickle
from skimage.transform import resize
import numpy as np
import cv2

EMPTY = True
NON_EMPTY = False

"""Load the trained classifier once so we can reuse it for every parking spot."""
MODEL = pickle.load(open("data/model/model.p", "rb"))


def empty_or_not(spot_bgr):
    # The model expects a fixed-size numeric input, so we resize the crop first.
    # Each parking spot is passed in as a small BGR image crop.
    flat_data = []
    img_resized = resize(spot_bgr, (15, 15, 3))

    # Flatten the 15x15x3 image into a single row of numbers.
    flat_data.append(img_resized.flatten())
    flat_data = np.array(flat_data)

    # The model returns a class label:
    # 0 means empty, anything else means occupied.
    y_output = MODEL.predict(flat_data)
    if y_output[0] == 0:
        return EMPTY
    else:
        return NON_EMPTY


def get_parking_spots_bboxes(connected_components):
    # OpenCV connected components returns metadata for each detected region.
    # We only care about the bounding box for each parking slot region.
    (totalLabels, label_ids, values, centroid) = connected_components

    slots = []
    coef = 1

    # Label 0 is the background, so start at 1 to skip it.
    for i in range(1, totalLabels):
        # Extract the bounding-box coordinates for this component.
        x1 = int(values[i, cv2.CC_STAT_LEFT] * coef)
        y1 = int(values[i, cv2.CC_STAT_TOP] * coef)
        w = int(values[i, cv2.CC_STAT_WIDTH] * coef)
        h = int(values[i, cv2.CC_STAT_HEIGHT] * coef)

        slots.append([x1, y1, w, h])
    return slots
