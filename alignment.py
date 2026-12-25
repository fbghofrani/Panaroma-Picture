
import math
import random

import cv2
import numpy as np

eTranslate = 0
eHomography = 1


def computeHomography(f1, f2, matches, A_out=None):
    """
    Estimate homography using Direct Linear Transform (DLT).
    """

    num_matches = len(matches)

    if num_matches < 4:
        raise ValueError("At least 4 matches are required.")

    A = np.zeros((2 * num_matches, 9), dtype=float)

    for i, m in enumerate(matches):
        a_x, a_y = f1[m.queryIdx].pt
        b_x, b_y = f2[m.trainIdx].pt

        A[2*i] = [
            -a_x, -a_y, -1,
            0, 0, 0,
            b_x*a_x, b_x*a_y, b_x
        ]

        A[2*i+1] = [
            0, 0, 0,
            -a_x, -a_y, -1,
            b_y*a_x, b_y*a_y, b_y
        ]

    U, s, Vt = np.linalg.svd(A)

    if A_out is not None:
        A_out[:] = A

    H = Vt[-1].reshape(3, 3)

    if abs(H[2, 2]) > 1e-10:
        H = H / H[2, 2]

    return H


def alignPair(f1, f2, matches, m, nRANSAC, RANSACthresh):
    """
    Estimate transformation using RANSAC.
    """

    num_samples = 1 if m == eTranslate else 4

    if m not in (eTranslate, eHomography):
        raise ValueError("Invalid motion model.")

    if len(matches) < num_samples:
        return np.eye(3)

    best_inliers = []

    for iteration in range(nRANSAC):

        sample_indices = random.sample(
            range(len(matches)), num_samples
        )

        sample_matches = [matches[i] for i in sample_indices]

        try:
            if m == eTranslate:

                match = sample_matches[0]

                x1, y1 = f1[match.queryIdx].pt
                x2, y2 = f2[match.trainIdx].pt

                M = np.array([
                    [1, 0, x2 - x1],
                    [0, 1, y2 - y1],
                    [0, 0, 1]
                ], dtype=float)

            else:
                M = computeHomography(
                    f1, f2, sample_matches
                )

            if not np.all(np.isfinite(M)):
                continue

            inliers = getInliers(
                f1, f2, matches, M, RANSACthresh
            )

            if len(inliers) > len(best_inliers):
                best_inliers = inliers

        except (np.linalg.LinAlgError, ValueError):
            continue

    if len(best_inliers) < num_samples:
        return np.eye(3)

    return leastSquaresFit(
        f1, f2, matches, m, best_inliers
    )


def getInliers(f1, f2, matches, M, RANSACthresh):
    """
    Find inlier matches using Euclidean distance.
    """

    inlier_indices = []

    for i in range(len(matches)):

        match = matches[i]

        x1, y1 = f1[match.queryIdx].pt
        x2, y2 = f2[match.trainIdx].pt

        point = np.array([x1, y1, 1.0])

        transformed = M @ point

        if abs(transformed[2]) < 1e-10:
            continue

        transformed = transformed / transformed[2]

        distance = math.sqrt(
            (transformed[0] - x2) ** 2 +
            (transformed[1] - y2) ** 2
        )

        if distance < RANSACthresh:
            inlier_indices.append(i)

    return inlier_indices


def leastSquaresFit(f1, f2, matches, m, inlier_indices):
    """
    Estimate final transformation using all inliers.
    """

    M = np.eye(3)

    if len(inlier_indices) == 0:
        return M

    if m == eTranslate:

        u = 0.0
        v = 0.0

        for i in inlier_indices:

            match = matches[i]

            x1, y1 = f1[match.queryIdx].pt
            x2, y2 = f2[match.trainIdx].pt

            u += x2 - x1
            v += y2 - y1

        u /= len(inlier_indices)
        v /= len(inlier_indices)

        M[0, 2] = u
        M[1, 2] = v

    elif m == eHomography:

        inlier_matches = [
            matches[i] for i in inlier_indices
        ]

        M = computeHomography(
            f1, f2, inlier_matches
        )

    else:
        raise Exception("Error: Invalid motion model.")

    return M
