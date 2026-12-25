
import math
import sys

import cv2
import numpy as np
from sys import argv as args
from scipy.ndimage.filters import gaussian_filter

extra_credit = 0

if '--extra-credit' in list(p.strip() for p in args):
    extra_credit = 1


class ImageInfo:
    def __init__(self, name, img, position):
        self.name = name
        self.img = img
        self.position = position



def imageBoundingBox(img, M):
    """
    Compute the bounding box of a transformed image.
    """

    h, w = img.shape[:2]

    corners = np.array([
        [0, 0, 1],
        [w - 1, 0, 1],
        [0, h - 1, 1],
        [w - 1, h - 1, 1]
    ]).T

    transformed = M @ corners

    transformed = transformed[:2, :] / transformed[2, :]

    minX = np.min(transformed[0, :])
    minY = np.min(transformed[1, :])
    maxX = np.max(transformed[0, :])
    maxY = np.max(transformed[1, :])

    return int(minX), int(minY), int(maxX), int(maxY)


def accumulateBlend(img, acc, M, blendWidth):
    """
    Add an image to the accumulator using weighted blending.
    """

    h, w = img.shape[:2]

    weight = np.minimum(
        np.minimum(np.arange(w) + 1, np.arange(w, 0, -1)),
        blendWidth
    )

    weight = weight.astype(float) / blendWidth
    weight = np.tile(weight, (h, 1))

    warped_img = cv2.warpPerspective(
        img.astype(float),
        M,
        (acc.shape[1], acc.shape[0])
    )

    warped_weight = cv2.warpPerspective(
        weight,
        M,
        (acc.shape[1], acc.shape[0])
    )

    for c in range(3):
        acc[:, :, c] += warped_img[:, :, c] * warped_weight

    acc[:, :, 3] += warped_weight


def normalizeBlend(acc):
    """
    Normalize the accumulated image using its weights.
    """

    img = np.zeros_like(acc[:, :, :3])

    weights = acc[:, :, 3]

    valid = weights > 0

    for c in range(3):
        img[:, :, c][valid] = (
            acc[:, :, c][valid] / weights[valid]
        )

    img = np.clip(img, 0, 255).astype(np.uint8)

    return img


def getAccSize(ipv):
    """
    Calculate the size of the accumulator image.
    """

    minX = np.inf
    minY = np.inf
    maxX = -np.inf
    maxY = -np.inf

    channels = -1
    width = -1

    for i in ipv:

        M = i.position
        img = i.img

        _, w, c = img.shape

        if channels == -1:
            channels = c
            width = w

        min_x, min_y, max_x, max_y = imageBoundingBox(img, M)

        minX = min(minX, min_x)
        minY = min(minY, min_y)
        maxX = max(maxX, max_x)
        maxY = max(maxY, max_y)

    accWidth = int(math.ceil(maxX) - math.floor(minX))
    accHeight = int(math.ceil(maxY) - math.floor(minY))

    print('accWidth, accHeight:', (accWidth, accHeight))

    translation = np.array([
        [1, 0, -minX],
        [0, 1, -minY],
        [0, 0, 1]
    ])

    return accWidth, accHeight, channels, width, translation


def pasteImages(ipv, translation, blendWidth, accWidth, accHeight, channels):

    acc = np.zeros((accHeight, accWidth, channels + 1))

    for count, i in enumerate(ipv):

        M = i.position
        img = i.img

        M_trans = translation.dot(M)

        accumulateBlend(img, acc, M_trans, blendWidth)

    return acc


def getDriftParams(ipv, translation, width):

    for count, i in enumerate(ipv):

        if count != 0 and count != (len(ipv) - 1):
            continue

        M = i.position

        M_trans = translation.dot(M)

        p = np.array([0.5 * width, 0, 1])

        p = M_trans.dot(p)

        if count == 0:
            x_init, y_init = p[:2] / p[2]

        if count == (len(ipv) - 1):
            x_final, y_final = p[:2] / p[2]

    return x_init, y_init, x_final, y_final


def computeDrift(x_init, y_init, x_final, y_final, width):

    A = np.identity(3)

    drift = float(y_final - y_init)

    length = float(x_final - x_init)

    A[0, 2] = -0.5 * width

    A[1, 0] = -drift / length

    return A


def blendImages(ipv, blendWidth, is360=False, A_out=None):

    accWidth, accHeight, channels, width, translation = getAccSize(ipv)

    acc = pasteImages(
        ipv,
        translation,
        blendWidth,
        accWidth,
        accHeight,
        channels
    )

    compImage = normalizeBlend(acc)

    outputWidth = (accWidth - width) if is360 else accWidth

    x_init, y_init, x_final, y_final = getDriftParams(
        ipv, translation, width
    )

    A = np.identity(3)

    if is360:

        A[0, 2] = -0.5 * width

        length = x_final - x_init

        if length != 0:
            drift = y_final - y_init
            A[1, 0] = -drift / length

    if A_out is not None:
        A_out[:] = A

    croppedImage = cv2.warpPerspective(
        compImage,
        A,
        (outputWidth, accHeight),
        flags=cv2.INTER_LINEAR
    )

    return croppedImage
